/**
 * Reusable hook for managing file attachments in chat/research inputs.
 *
 * Handles file uploads, URL ingestion, YouTube detection, and tracks
 * attached documents for RAG query scoping. Designed to be used with
 * any input component — not tied to chat specifically.
 *
 * @example
 * ```tsx
 * const { attachments, addFiles, addUrl, removeAttachment, clearAttachments } = useFileAttachment()
 * ```
 */

import { useState, useCallback, useMemo, useEffect, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useUploadDocument, useIngestUrl } from '@/hooks/mutations/use-document-mutations'
import { queryKeys } from '@/lib/query-keys'
import api from '@/lib/api'

export type AttachmentType = 'file' | 'url' | 'youtube'
export type AttachmentStatus = 'uploading' | 'processing' | 'ready' | 'error'

export interface Attachment {
    /** Unique identifier for this attachment */
    id: string
    /** Display name (filename or domain+path for URLs) */
    name: string
    /** Source type for icon/badge rendering */
    type: AttachmentType
    /** Current status */
    status: AttachmentStatus
    /** Backend document ID once uploaded/ingested */
    documentId?: string
    /** Original URL for url/youtube types */
    sourceUrl?: string
    /** File size in bytes (files only) */
    size?: number
    /** MIME type (files only) */
    mimeType?: string
    /** Error message from backend (for tooltip display) */
    errorMessage?: string
}

const MAX_POLL_COUNT = 120 // 120 × 3s = 6 minutes

const YOUTUBE_PATTERNS = [
    /youtube\.com\/watch/,
    /youtu\.be\//,
    /youtube\.com\/embed/,
    /youtube\.com\/shorts/,
]

/** Extract a readable name from a URL (domain + path, max 40 chars). */
function urlToDisplayName(url: string): string {
    try {
        const parsed = new URL(url)
        const path = parsed.pathname === '/' ? '' : parsed.pathname
        const display = `${parsed.hostname}${path}`
        return display.length > 40 ? display.slice(0, 37) + '...' : display
    } catch {
        return url.slice(0, 40)
    }
}

function isYouTubeUrl(url: string): boolean {
    return YOUTUBE_PATTERNS.some(pattern => pattern.test(url))
}

let attachmentCounter = 0
function generateId(): string {
    return `att_${Date.now()}_${++attachmentCounter}`
}

/**
 * Manages file attachments for inline upload in chat/research inputs.
 *
 * Delegates actual upload/ingestion to the documents store — this hook
 * only manages the UI state (attachment list, status tracking).
 *
 * @returns Attachment state and actions
 */
export function useFileAttachment() {
    const [attachments, setAttachments] = useState<Attachment[]>([])
    const uploadMutation = useUploadDocument()
    const ingestUrlMutation = useIngestUrl()

    const addFiles = useCallback((files: File[]) => {
        const newAttachments: Attachment[] = files.map(file => ({
            id: generateId(),
            name: file.name,
            type: 'file' as const,
            status: 'uploading' as const,
            size: file.size,
            mimeType: file.type,
        }))

        setAttachments(prev => [...prev, ...newAttachments])

        // Trigger uploads — set to 'processing' on success (backend still processing)
        files.forEach((file, i) => {
            const attId = newAttachments[i].id
            uploadMutation.mutateAsync({ file })
                .then((doc) => {
                    setAttachments(prev => prev.map(att =>
                        att.id === attId
                            ? { ...att, status: 'processing' as const, documentId: doc.id }
                            : att
                    ))
                })
                .catch((err: any) => {
                    const errorMessage = err?.response?.data?.detail || undefined
                    setAttachments(prev => prev.map(att =>
                        att.id === attId
                            ? { ...att, status: 'error' as const, errorMessage }
                            : att
                    ))
                })
        })
    }, [uploadMutation])

    const addUrl = useCallback(async (url: string) => {
        let trimmed = url.trim()
        if (!trimmed) return

        // Auto-prepend https:// if no protocol specified
        if (!/^https?:\/\//i.test(trimmed)) {
            trimmed = `https://${trimmed}`
        }

        const type: AttachmentType = isYouTubeUrl(trimmed) ? 'youtube' : 'url'
        const id = generateId()

        setAttachments(prev => [...prev, {
            id,
            name: urlToDisplayName(trimmed),
            type,
            status: 'uploading',
            sourceUrl: trimmed,
        }])

        try {
            const result = await ingestUrlMutation.mutateAsync({ url: trimmed })
            const docId = result?.id

            setAttachments(prev => prev.map(att =>
                att.id === id
                    ? {
                        ...att,
                        status: docId ? 'processing' : 'error',
                        documentId: docId ?? undefined,
                    }
                    : att
            ))
        } catch (err: any) {
            const errorMessage = err?.response?.data?.detail || undefined
            setAttachments(prev => prev.map(att =>
                att.id === id
                    ? { ...att, status: 'error' as const, errorMessage }
                    : att
            ))
        }
    }, [ingestUrlMutation])

    // Poll backend status for attachments in 'processing' state
    const queryClient = useQueryClient()
    const pollRef = useRef<ReturnType<typeof setInterval> | null>(null)
    const pollCountsRef = useRef<Record<string, number>>({})

    useEffect(() => {
        const processingAtts = attachments.filter(
            (att) => att.status === 'processing' && att.documentId
        )

        if (processingAtts.length === 0) {
            if (pollRef.current) {
                clearInterval(pollRef.current)
                pollRef.current = null
            }
            return
        }

        // Poll every 3s
        const poll = async () => {
            for (const att of processingAtts) {
                // Timeout: stop polling after MAX_POLL_COUNT cycles (6 min at 3s)
                const counts = pollCountsRef.current
                counts[att.id] = (counts[att.id] ?? 0) + 1
                if (counts[att.id] > MAX_POLL_COUNT) {
                    delete counts[att.id]
                    setAttachments((prev) =>
                        prev.map((a) =>
                            a.id === att.id
                                ? { ...a, status: 'error' as const, errorMessage: 'Processing timed out. Please try again.' }
                                : a
                        )
                    )
                    continue
                }

                try {
                    const response = await api.get(`/documents/${att.documentId}`)
                    const status = response.data?.status
                    if (status === 'completed') {
                        delete counts[att.id]
                        setAttachments((prev) =>
                            prev.map((a) =>
                                a.id === att.id ? { ...a, status: 'ready' as const } : a
                            )
                        )
                        // Invalidate document list cache so Sources page updates too
                        queryClient.invalidateQueries({ queryKey: queryKeys.documents.all })
                    } else if (status === 'failed') {
                        delete counts[att.id]
                        const errorMsg = response.data?.processing_error || response.data?.processingError
                        setAttachments((prev) =>
                            prev.map((a) =>
                                a.id === att.id
                                    ? { ...a, status: 'error' as const, errorMessage: errorMsg || undefined }
                                    : a
                            )
                        )
                    }
                } catch {
                    // Ignore polling errors — will retry next interval
                }
            }
        }

        // Run immediately + set interval
        poll()
        pollRef.current = setInterval(poll, 3_000)

        return () => {
            if (pollRef.current) {
                clearInterval(pollRef.current)
                pollRef.current = null
            }
        }
    }, [attachments, queryClient])

    const removeAttachment = useCallback((id: string) => {
        setAttachments(prev => prev.filter(att => att.id !== id))
    }, [])

    const clearAttachments = useCallback(() => {
        setAttachments([])
    }, [])

    const attachedDocumentIds = useMemo(
        () => attachments
            .filter(att => att.documentId)
            .map(att => att.documentId!),
        [attachments]
    )

    const isUploading = attachments.some(att => att.status === 'uploading')
    const hasAttachments = attachments.length > 0
    const attachmentCount = attachments.length

    return {
        attachments,
        addFiles,
        addUrl,
        removeAttachment,
        clearAttachments,
        attachedDocumentIds,
        isUploading,
        hasAttachments,
        attachmentCount,
    }
}
