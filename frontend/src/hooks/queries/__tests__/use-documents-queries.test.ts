import { renderHook, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { useDocumentsQuery, useFolderTreeQuery, useUploadLimitsQuery, useFolderSharesQuery } from '../use-documents-queries'
import api from '@/lib/api'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
    },
}))

vi.mock('@/stores/auth-store', () => ({
    useAuth: vi.fn(() => ({
        isAuthenticated: true,
    })),
}))

const mockApi = vi.mocked(api)

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: {
            queries: { retry: false, gcTime: 0 },
        },
    })
    return function Wrapper({ children }: { children: React.ReactNode }) {
        return createElement(QueryClientProvider, { client: queryClient }, children)
    }
}

describe('useDocumentsQuery', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches documents without folder filter', async () => {
        const mockDocs = {
            items: [
                { id: '1', title: 'Doc 1', filename: 'doc1.pdf' },
                { id: '2', title: 'Doc 2', filename: 'doc2.pdf' },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockDocs })

        const { result } = renderHook(() => useDocumentsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toHaveLength(2)
        expect(mockApi.get).toHaveBeenCalledWith('/documents/')
    })

    it('fetches documents with folder filter', async () => {
        mockApi.get.mockResolvedValueOnce({ data: { items: [] } })

        const { result } = renderHook(() => useDocumentsQuery('folder-abc'), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(mockApi.get).toHaveBeenCalledWith('/documents/?collection_id=folder-abc')
    })

    it('normalizes folderId from collection', async () => {
        const mockDocs = {
            items: [
                { id: '1', title: 'Doc 1', collection: { id: 'col-1', name: 'Folder' } },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockDocs })

        const { result } = renderHook(() => useDocumentsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data?.[0].folderId).toBe('col-1')
    })

    it('handles API error', async () => {
        mockApi.get.mockRejectedValueOnce(new Error('Forbidden'))

        const { result } = renderHook(() => useDocumentsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isError).toBe(true)
        })
    })
})

describe('useFolderTreeQuery', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches folder tree', async () => {
        const mockTree = [
            { id: '1', name: 'Folder A', documentCount: 5 },
            { id: '2', name: 'Folder B', documentCount: 3 },
        ]
        mockApi.get.mockResolvedValueOnce({ data: mockTree })

        const { result } = renderHook(() => useFolderTreeQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toEqual(mockTree)
        expect(mockApi.get).toHaveBeenCalledWith('/documents/collections/tree')
    })
})

describe('useUploadLimitsQuery', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches upload limits', async () => {
        const mockLimits = {
            tier: 'starter',
            maxFilesPerUpload: 10,
            maxUploadSizeBytes: 52428800,
            currentDocumentCount: 5,
        }
        mockApi.get.mockResolvedValueOnce({ data: mockLimits })

        const { result } = renderHook(() => useUploadLimitsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toEqual(mockLimits)
        expect(mockApi.get).toHaveBeenCalledWith('/documents/upload-limits')
    })

    it('returns null on error', async () => {
        mockApi.get.mockRejectedValueOnce(new Error('Not found'))

        const { result } = renderHook(() => useUploadLimitsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isError).toBe(true)
        })
    })
})

describe('useFolderSharesQuery', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches shares for a folder', async () => {
        const mockShares = {
            shares: [
                { id: 's1', sharedWithEmail: 'user@example.com', permission: 'viewer' },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockShares })

        const { result } = renderHook(() => useFolderSharesQuery('folder-1'), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toEqual(mockShares.shares)
        expect(mockApi.get).toHaveBeenCalledWith('/folders/folder-1/shares')
    })

    it('does not fetch when folderId is null', () => {
        const { result } = renderHook(() => useFolderSharesQuery(null), {
            wrapper: createWrapper(),
        })

        expect(result.current.fetchStatus).toBe('idle')
        expect(mockApi.get).not.toHaveBeenCalled()
    })
})

describe('useDocumentsQuery smart polling', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches documents with processing status', async () => {
        const mockDocs = {
            items: [
                { id: '1', title: 'Done', status: 'completed' },
                { id: '2', title: 'Still Going', status: 'processing' },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockDocs })

        const { result } = renderHook(() => useDocumentsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toHaveLength(2)
        expect(result.current.data?.[1].status).toBe('processing')
    })

    it('returns documents with pending status', async () => {
        const mockDocs = {
            items: [
                { id: '1', title: 'Pending Doc', status: 'pending' },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockDocs })

        const { result } = renderHook(() => useDocumentsQuery(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.data?.[0].status).toBe('pending')
        })
    })
})
