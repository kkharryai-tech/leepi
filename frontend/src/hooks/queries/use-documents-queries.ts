/**
 * TanStack Query hooks for the documents domain (read operations).
 *
 * Replaces fetchDocuments, fetchFolderTree, fetchUploadLimits, fetchFolderShares
 * from documents-store.ts. Provides automatic caching, deduplication, and
 * background refetch.
 */
import { useQuery } from '@tanstack/react-query'
import { useRef } from 'react'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'
import { useAuth } from '@/stores/auth-store'

const POLL_MAX_DURATION_MS = 2 * 60 * 1000 // 2 minutes

// ── Types ──────────────────────────────────────────────────────────────────────

export type DocumentStatus = 'pending' | 'processing' | 'completed' | 'failed'
export type SharePermission = 'viewer' | 'editor'

export interface Document {
    id: string
    title: string
    filename: string
    fileType: string
    fileSize: number
    status: DocumentStatus
    createdAt: string
    updatedAt?: string
    folderId?: string
    metadata?: Record<string, any>
    collection?: { id: string; name: string } | null
    sourceType?: 'file' | 'url' | 'youtube'
    sourceUrl?: string
    autoSummary?: string | null
    detectedVertical?: string | null
    documentType?: string | null
}

export interface Folder {
    id: string
    name: string
    description: string | null
    color: string | null
    icon: string | null
    isDefault: boolean
    documentCount: number
    createdAt: string
    updatedAt?: string
}

export interface FolderShare {
    id: string
    folderId: string
    folderName: string
    sharedWithUserId: string
    sharedWithEmail: string
    sharedWithName?: string
    sharedByUserId?: string
    sharedByEmail?: string
    permission: SharePermission
    createdAt: string
    updatedAt: string
}

export interface UploadLimits {
    tier: string
    isEnterprise: boolean
    maxFilesPerUpload: number
    maxUploadSizeBytes: number
    maxDocuments: number
    currentDocumentCount: number
    documentsRemaining: number
    nextTier: {
        name: string
        maxFilesPerUpload: number
        maxUploadSizeBytes: number
        maxDocuments: number
        priceMonthlyDollars: number
    } | null
}

// ── Queries ────────────────────────────────────────────────────────────────────

/**
 * Fetches documents, optionally filtered by folder.
 *
 * @param folderId - Filter by collection/folder ID (undefined = all documents)
 * @returns Query result with normalized Document array
 */
export function useDocumentsQuery(folderId?: string | null) {
    const { isAuthenticated } = useAuth()
    const pollStartRef = useRef<number | null>(null)

    return useQuery({
        queryKey: queryKeys.documents.byFolder(folderId),
        queryFn: async () => {
            const params = new URLSearchParams({ page_size: '100' })
            if (folderId) params.set('collection_id', folderId)
            const response = await api.get(`/documents/?${params.toString()}`)
            const docs = (response.data.items || []).map((doc: any) => ({
                ...doc,
                folderId: doc.collection?.id ?? doc.folderId ?? undefined,
            }))
            return docs as Document[]
        },
        enabled: isAuthenticated,
        // Poll every 3s while any document is processing/pending, cap at 2 minutes
        refetchInterval: (query) => {
            const docs = query.state.data
            if (!docs) return false
            const hasProcessing = docs.some(
                (d) => d.status === 'processing' || d.status === 'pending'
            )
            if (!hasProcessing) {
                pollStartRef.current = null
                return false
            }
            // Start tracking when polling begins
            if (!pollStartRef.current) {
                pollStartRef.current = Date.now()
            }
            // Stop polling after 2 minutes to prevent infinite refetch
            if (Date.now() - pollStartRef.current > POLL_MAX_DURATION_MS) {
                return false
            }
            return 3_000
        },
    })
}

/**
 * Fetches the folder tree (all collections).
 *
 * @returns Query result with Folder array
 */
export function useFolderTreeQuery() {
    return useQuery({
        queryKey: queryKeys.documents.tree(),
        queryFn: async () => {
            const response = await api.get('/documents/collections/tree')
            return response.data as Folder[]
        },
    })
}

/**
 * Fetches tier-based upload limits.
 *
 * @returns Query result with UploadLimits
 */
export function useUploadLimitsQuery() {
    return useQuery({
        queryKey: queryKeys.documents.limits(),
        queryFn: async () => {
            const response = await api.get('/documents/upload-limits')
            return response.data as UploadLimits
        },
    })
}


/**
 * Fetches shares for a specific folder.
 *
 * @param folderId - Folder to fetch shares for (null = disabled)
 * @returns Query result with FolderShare array
 */
export function useFolderSharesQuery(folderId: string | null) {
    return useQuery({
        queryKey: queryKeys.documents.shares(folderId!),
        queryFn: async () => {
            const response = await api.get(`/folders/${folderId}/shares`)
            return response.data.shares as FolderShare[]
        },
        enabled: !!folderId,
    })
}
