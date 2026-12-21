/**
 * TanStack Query mutation hooks for the documents domain.
 *
 * Replaces imperative store actions (uploadDocument, deleteDocument, etc.)
 * with declarative mutations that auto-invalidate related queries on success.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'
import { getErrorMessage, isTierLimitError, getTierLimitInfo, getTierDisplayName } from '@/lib/error-utils'
import { trackEvent } from '@/lib/analytics'
import type { Document, SharePermission } from '@/hooks/queries/use-documents-queries'

// ── Document Mutations ─────────────────────────────────────────────────────────

/**
 * Uploads a document with progress tracking.
 *
 * @param onProgress - Callback for upload progress (0-100)
 * @returns Mutation with `mutate({ file, folderId?, onProgress? })`
 */
export function useUploadDocument() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            file,
            folderId,
            onProgress,
        }: {
            file: File
            folderId?: string
            onProgress?: (progress: number) => void
        }) => {
            const formData = new FormData()
            formData.append('file', file)
            if (folderId) {
                formData.append('collection_id', folderId)
            }

            const response = await api.post('/documents/', formData, {
                headers: { 'Content-Type': 'multipart/form-data' },
                onUploadProgress: (progressEvent) => {
                    const progress = progressEvent.total
                        ? Math.round((progressEvent.loaded * 100) / progressEvent.total)
                        : 0
                    onProgress?.(progress)
                },
            })

            const newDoc = response.data
            if (!newDoc.createdAt) {
                newDoc.createdAt = new Date().toISOString()
            }
            return newDoc as Document
        },
        onSuccess: (_data, { file }) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
            trackEvent('document_uploaded', { fileName: file.name, fileSize: file.size, mimeType: file.type })
            toast.success(`"${file.name}" uploaded`, {
                description: 'Processing in background...',
            })
        },
        onError: (error: any, { file }) => {
            if (isTierLimitError(error)) {
                const info = getTierLimitInfo(error)
                trackEvent('tier_limit_hit', { feature: 'document_upload', required_tier: info.requiredTier })
                toast.error(`"${file.name}" requires a plan upgrade`, {
                    description: info.message,
                    action: {
                        label: `Upgrade to ${getTierDisplayName(info.requiredTier)}`,
                        onClick: () => { window.location.href = '/settings?tab=usage' },
                    },
                    duration: 8000,
                })
            } else {
                toast.error(`"${file.name}" failed to upload`, {
                    description: getErrorMessage(error, 'Upload failed'),
                })
            }
        },
    })
}

/**
 * Ingests a URL as a document.
 *
 * @returns Mutation with `mutateAsync({ url, title?, folderId? })` returning the document ID
 */
export function useIngestUrl() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            url,
            title,
            folderId,
        }: {
            url: string
            title?: string
            folderId?: string
        }) => {
            const response = await api.post('/documents/from-url', {
                url,
                title: title || undefined,
                collection_id: folderId || undefined,
            })
            return response.data
        },
        onSuccess: (data, { url }) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
            trackEvent('document_url_ingested', { url: new URL(url).hostname })
            toast.success('URL ingested', {
                description: `"${data.title}" is processing...`,
            })
        },
        onError: (error: any) => {
            if (isTierLimitError(error)) {
                const info = getTierLimitInfo(error)
                trackEvent('tier_limit_hit', { feature: 'url_ingestion', required_tier: info.requiredTier })
                toast.error('Plan upgrade required', {
                    description: info.message,
                    action: {
                        label: `Upgrade to ${getTierDisplayName(info.requiredTier)}`,
                        onClick: () => { window.location.href = '/settings?tab=usage' },
                    },
                    duration: 8000,
                })
            } else {
                toast.error('URL ingestion failed', {
                    description: getErrorMessage(error, 'Could not ingest the URL'),
                })
            }
        },
    })
}

/**
 * Deletes a document.
 *
 * @returns Mutation with `mutate(documentId)`
 */
export function useDeleteDocument() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async (id: string) => {
            await api.delete(`/documents/${id}`)
        },
        onSuccess: (_data, id) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
            trackEvent('document_deleted', { documentId: id })
        },
    })
}

/**
 * Updates a document.
 *
 * @returns Mutation with `mutate({ id, data })`
 */
export function useUpdateDocument() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({ id, data }: { id: string; data: Partial<Document> }) => {
            const response = await api.patch(`/documents/${id}`, data)
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

/**
 * Downloads a document as a blob.
 *
 * @returns Mutation with `mutate({ id, title })`
 */
export function useDownloadDocument() {
    return useMutation({
        mutationFn: async ({ id, title }: { id: string; title: string }) => {
            const response = await api.get(`/documents/${id}/download`, {
                responseType: 'blob',
            })

            const url = window.URL.createObjectURL(new Blob([response.data]))
            const link = document.createElement('a')
            link.href = url
            link.setAttribute('download', title)
            document.body.appendChild(link)
            link.click()
            link.remove()
            window.URL.revokeObjectURL(url)
        },
    })
}

/**
 * Moves a document to a different folder.
 *
 * @returns Mutation with `mutate({ documentId, folderId })`
 */
export function useMoveDocument() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            documentId,
            folderId,
        }: {
            documentId: string
            folderId: string | null
        }) => {
            await api.post(`/documents/${documentId}/move`, null, {
                params: { folder_id: folderId },
            })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

// ── Folder Mutations ───────────────────────────────────────────────────────────

/**
 * Creates a new folder.
 *
 * @returns Mutation with `mutateAsync({ name, parentId })` returning the created Folder
 */
export function useCreateFolder() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            name,
            parentId,
        }: {
            name: string
            parentId?: string | null
        }) => {
            const response = await api.post('/documents/collections', {
                name,
                parentId: parentId || null,
            })
            return response.data
        },
        onSuccess: (_data, { name }) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
            trackEvent('collection_created', { name })
        },
    })
}

/**
 * Renames a folder.
 *
 * @returns Mutation with `mutate({ folderId, name })`
 */
export function useRenameFolder() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({ folderId, name }: { folderId: string; name: string }) => {
            await api.patch(`/documents/collections/${folderId}`, { name })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

/**
 * Moves a folder to a new parent.
 *
 * @returns Mutation with `mutate({ folderId, newParentId })`
 */
export function useMoveFolder() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            folderId,
            newParentId,
        }: {
            folderId: string
            newParentId: string | null
        }) => {
            await api.post(`/documents/collections/${folderId}/move`, { newParentId })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

/**
 * Deletes a folder.
 *
 * @returns Mutation with `mutate(folderId)`
 */
export function useDeleteFolder() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async (folderId: string) => {
            await api.delete(`/documents/collections/${folderId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

// ── Sharing Mutations ──────────────────────────────────────────────────────────

/**
 * Shares a folder with a user.
 *
 * @returns Mutation with `mutate({ folderId, userId, permission })`
 */
export function useShareFolder() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            folderId,
            userId,
            permission,
        }: {
            folderId: string
            userId: string
            permission: SharePermission
        }) => {
            const response = await api.post(`/folders/${folderId}/share`, {
                userId,
                permission,
            })
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

/**
 * Updates a share's permission level.
 *
 * @returns Mutation with `mutate({ folderId, userId, permission })`
 */
export function useUpdateSharePermission() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            folderId,
            userId,
            permission,
        }: {
            folderId: string
            userId: string
            permission: SharePermission
        }) => {
            await api.patch(`/folders/${folderId}/share/${userId}`, { permission })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}

/**
 * Revokes a folder share.
 *
 * @returns Mutation with `mutate({ folderId, userId })`
 */
export function useRevokeShare() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({
            folderId,
            userId,
        }: {
            folderId: string
            userId: string
        }) => {
            await api.delete(`/folders/${folderId}/share/${userId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
        },
    })
}
