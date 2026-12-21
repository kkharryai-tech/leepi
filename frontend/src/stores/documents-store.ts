/**
 * Documents Store — Client-only state for the documents domain.
 *
 * Server state (fetching, caching, mutations) has been migrated to TanStack Query:
 * - Queries: @/hooks/queries/use-documents-queries
 * - Mutations: @/hooks/mutations/use-document-mutations
 *
 * This store retains ONLY client-side UI state:
 * - selectedFolderId, breadcrumbs (folder navigation)
 * - uploadQueue (transient upload progress tracking)
 * - urlIngesting (URL ingestion loading state)
 */
import { create } from 'zustand'
import api from '@/lib/api'

// Re-export types from the query hooks for backwards compatibility
export type {
    Document,
    DocumentStatus,
    Folder,
    FolderShare,
    SharePermission,
    UploadLimits,
} from '@/hooks/queries/use-documents-queries'

import type { Folder } from '@/hooks/queries/use-documents-queries'

interface UploadQueueItem {
    file: File
    progress: number
    status: 'pending' | 'uploading' | 'completed' | 'error'
    error?: string
}

interface DocumentsClientState {
    // Folder navigation
    selectedFolderId: string | null
    breadcrumbs: Folder[]

    // Upload progress tracking (transient UI state)
    uploadQueue: UploadQueueItem[]

    // URL ingestion loading
    urlIngesting: boolean

    // Actions
    selectFolder: (folderId: string | null) => Promise<void>
    setSelectedFolderId: (folderId: string | null) => void

    // Upload queue management
    addToUploadQueue: (file: File) => void
    updateUploadProgress: (file: File, progress: number) => void
    setUploadStatus: (file: File, status: UploadQueueItem['status'], error?: string) => void
    removeFromUploadQueue: (file: File) => void

    // URL ingestion state
    setUrlIngesting: (ingesting: boolean) => void
}

export const useDocuments = create<DocumentsClientState>((set) => ({
    selectedFolderId: null,
    breadcrumbs: [],
    uploadQueue: [],
    urlIngesting: false,

    selectFolder: async (folderId: string | null) => {
        set({ selectedFolderId: folderId })

        if (folderId) {
            try {
                const response = await api.get(`/documents/collections/${folderId}/ancestors`)
                set({ breadcrumbs: response.data })
            } catch {
                set({ breadcrumbs: [] })
            }
        } else {
            set({ breadcrumbs: [] })
        }
    },

    setSelectedFolderId: (folderId: string | null) => {
        set({ selectedFolderId: folderId })
    },

    addToUploadQueue: (file: File) => {
        set(state => ({
            uploadQueue: [...state.uploadQueue, { file, progress: 0, status: 'pending' }],
        }))
    },

    updateUploadProgress: (file: File, progress: number) => {
        set(state => ({
            uploadQueue: state.uploadQueue.map(item =>
                item.file === file ? { ...item, progress, status: 'uploading' as const } : item
            ),
        }))
    },

    setUploadStatus: (file: File, status: UploadQueueItem['status'], error?: string) => {
        set(state => ({
            uploadQueue: state.uploadQueue.map(item =>
                item.file === file ? { ...item, status, error } : item
            ),
        }))
    },

    removeFromUploadQueue: (file: File) => {
        set(state => ({
            uploadQueue: state.uploadQueue.filter(item => item.file !== file),
        }))
    },

    setUrlIngesting: (ingesting: boolean) => {
        set({ urlIngesting: ingesting })
    },
}))
