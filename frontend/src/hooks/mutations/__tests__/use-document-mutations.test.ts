import { renderHook, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import {
    useDeleteDocument,
    useUpdateDocument,
    useDownloadDocument,
    useMoveDocument,
    useCreateFolder,
    useRenameFolder,
    useMoveFolder,
    useDeleteFolder,
    useShareFolder,
    useUpdateSharePermission,
    useRevokeShare,
} from '../use-document-mutations'
import api from '@/lib/api'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
        patch: vi.fn(),
        delete: vi.fn(),
    },
}))

vi.mock('sonner', () => ({
    toast: {
        success: vi.fn(),
        error: vi.fn(),
    },
}))

const mockApi = vi.mocked(api)

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: {
            queries: { retry: false, gcTime: 0 },
            mutations: { retry: false },
        },
    })
    return function Wrapper({ children }: { children: React.ReactNode }) {
        return createElement(QueryClientProvider, { client: queryClient }, children)
    }
}

describe('useDeleteDocument', () => {
    beforeEach(() => vi.clearAllMocks())

    it('deletes a document', async () => {
        mockApi.delete.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useDeleteDocument(), {
            wrapper: createWrapper(),
        })

        result.current.mutate('doc-1')

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.delete).toHaveBeenCalledWith('/documents/doc-1')
    })
})

describe('useUpdateDocument', () => {
    beforeEach(() => vi.clearAllMocks())

    it('patches a document', async () => {
        mockApi.patch.mockResolvedValueOnce({ data: { id: 'doc-1', title: 'Updated' } })

        const { result } = renderHook(() => useUpdateDocument(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ id: 'doc-1', data: { title: 'Updated' } })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.patch).toHaveBeenCalledWith('/documents/doc-1', { title: 'Updated' })
    })
})

describe('useDownloadDocument', () => {
    beforeEach(() => vi.clearAllMocks())

    it('calls the download endpoint with blob responseType', async () => {
        const mockBlob = new Blob(['test content'])
        mockApi.get.mockResolvedValueOnce({ data: mockBlob })

        // Stub URL and DOM APIs used by the download mutation
        window.URL.createObjectURL = vi.fn().mockReturnValue('blob:test')
        window.URL.revokeObjectURL = vi.fn()

        const { result } = renderHook(() => useDownloadDocument(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ id: 'doc-1', title: 'test.pdf' })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.get).toHaveBeenCalledWith('/documents/doc-1/download', {
            responseType: 'blob',
        })
    })
})

describe('useMoveDocument', () => {
    beforeEach(() => vi.clearAllMocks())

    it('calls POST /documents/{id}/move with folder_id query param', async () => {
        mockApi.post.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useMoveDocument(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ documentId: 'doc-1', folderId: 'folder-2' })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith(
            '/documents/doc-1/move',
            null,
            { params: { folder_id: 'folder-2' } }
        )
    })

    it('passes folder_id=null to move to root', async () => {
        mockApi.post.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useMoveDocument(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ documentId: 'doc-1', folderId: null })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith(
            '/documents/doc-1/move',
            null,
            { params: { folder_id: null } }
        )
    })
})

describe('useCreateFolder', () => {
    beforeEach(() => vi.clearAllMocks())

    it('creates a folder', async () => {
        mockApi.post.mockResolvedValueOnce({ data: { id: 'new-folder', name: 'Test' } })

        const { result } = renderHook(() => useCreateFolder(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ name: 'Test', parentId: null })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith('/documents/collections', {
            name: 'Test',
            parentId: null,
        })
    })
})

describe('useRenameFolder', () => {
    beforeEach(() => vi.clearAllMocks())

    it('renames a folder', async () => {
        mockApi.patch.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useRenameFolder(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ folderId: 'f1', name: 'New Name' })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.patch).toHaveBeenCalledWith('/documents/collections/f1', {
            name: 'New Name',
        })
    })
})

describe('useMoveFolder', () => {
    beforeEach(() => vi.clearAllMocks())

    it('moves a folder', async () => {
        mockApi.post.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useMoveFolder(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ folderId: 'f1', newParentId: 'f2' })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith('/documents/collections/f1/move', {
            newParentId: 'f2',
        })
    })
})

describe('useDeleteFolder', () => {
    beforeEach(() => vi.clearAllMocks())

    it('deletes a folder', async () => {
        mockApi.delete.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useDeleteFolder(), {
            wrapper: createWrapper(),
        })

        result.current.mutate('f1')

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.delete).toHaveBeenCalledWith('/documents/collections/f1')
    })
})

describe('useShareFolder', () => {
    beforeEach(() => vi.clearAllMocks())

    it('shares a folder', async () => {
        mockApi.post.mockResolvedValueOnce({ data: { id: 'share-1' } })

        const { result } = renderHook(() => useShareFolder(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ folderId: 'f1', userId: 'u2', permission: 'viewer' as const })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith('/folders/f1/share', {
            userId: 'u2',
            permission: 'viewer',
        })
    })
})

describe('useUpdateSharePermission', () => {
    beforeEach(() => vi.clearAllMocks())

    it('updates share permission', async () => {
        mockApi.patch.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useUpdateSharePermission(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ folderId: 'f1', userId: 'u1', permission: 'editor' as const })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.patch).toHaveBeenCalledWith('/folders/f1/share/u1', {
            permission: 'editor',
        })
    })
})

describe('useRevokeShare', () => {
    beforeEach(() => vi.clearAllMocks())

    it('revokes a share', async () => {
        mockApi.delete.mockResolvedValueOnce({ data: {} })

        const { result } = renderHook(() => useRevokeShare(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ folderId: 'f1', userId: 'u1' })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.delete).toHaveBeenCalledWith('/folders/f1/share/u1')
    })
})
