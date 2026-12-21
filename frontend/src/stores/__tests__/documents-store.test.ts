/**
 * Tests for documents-store — folder navigation, breadcrumbs, upload queue management.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
    },
}))

// Must import after mock
import api from '@/lib/api'
import { useDocuments } from '../documents-store'

const mockApi = vi.mocked(api)

describe('documents-store', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        useDocuments.setState({
            selectedFolderId: null,
            breadcrumbs: [],
            uploadQueue: [],
            urlIngesting: false,
        })
    })

    // ─── Initial State ───

    it('should start with null selectedFolderId and empty breadcrumbs', () => {
        const state = useDocuments.getState()
        expect(state.selectedFolderId).toBeNull()
        expect(state.breadcrumbs).toEqual([])
        expect(state.uploadQueue).toEqual([])
        expect(state.urlIngesting).toBe(false)
    })

    // ─── Folder Navigation ───

    it('setSelectedFolderId should update folderId without fetching breadcrumbs', () => {
        useDocuments.getState().setSelectedFolderId('folder-1')

        expect(useDocuments.getState().selectedFolderId).toBe('folder-1')
        expect(mockApi.get).not.toHaveBeenCalled()
    })

    it('selectFolder should set folderId and fetch breadcrumbs', async () => {
        const mockBreadcrumbs = [
            { id: 'root', name: 'Root', parentId: null },
            { id: 'folder-1', name: 'Work', parentId: 'root' },
        ]
        mockApi.get.mockResolvedValueOnce({ data: mockBreadcrumbs })

        await useDocuments.getState().selectFolder('folder-1')

        expect(useDocuments.getState().selectedFolderId).toBe('folder-1')
        expect(useDocuments.getState().breadcrumbs).toEqual(mockBreadcrumbs)
        expect(mockApi.get).toHaveBeenCalledWith('/documents/collections/folder-1/ancestors')
    })

    it('selectFolder with null should clear breadcrumbs', async () => {
        // Pre-set some breadcrumbs
        useDocuments.setState({ breadcrumbs: [{ id: 'root', name: 'Root' }] as any })

        await useDocuments.getState().selectFolder(null)

        expect(useDocuments.getState().selectedFolderId).toBeNull()
        expect(useDocuments.getState().breadcrumbs).toEqual([])
        expect(mockApi.get).not.toHaveBeenCalled()
    })

    it('selectFolder should set empty breadcrumbs on API error', async () => {
        mockApi.get.mockRejectedValueOnce(new Error('Network error'))

        await useDocuments.getState().selectFolder('folder-1')

        expect(useDocuments.getState().selectedFolderId).toBe('folder-1')
        expect(useDocuments.getState().breadcrumbs).toEqual([])
    })

    // ─── Upload Queue ───

    it('addToUploadQueue should append a pending item', () => {
        const file = new File(['content'], 'test.pdf', { type: 'application/pdf' })

        useDocuments.getState().addToUploadQueue(file)

        const queue = useDocuments.getState().uploadQueue
        expect(queue).toHaveLength(1)
        expect(queue[0].file).toBe(file)
        expect(queue[0].progress).toBe(0)
        expect(queue[0].status).toBe('pending')
    })

    it('addToUploadQueue should append multiple items', () => {
        const file1 = new File(['a'], 'a.pdf')
        const file2 = new File(['b'], 'b.pdf')

        useDocuments.getState().addToUploadQueue(file1)
        useDocuments.getState().addToUploadQueue(file2)

        expect(useDocuments.getState().uploadQueue).toHaveLength(2)
    })

    it('updateUploadProgress should update progress and set status=uploading', () => {
        const file = new File(['content'], 'test.pdf')
        useDocuments.getState().addToUploadQueue(file)

        useDocuments.getState().updateUploadProgress(file, 50)

        const item = useDocuments.getState().uploadQueue[0]
        expect(item.progress).toBe(50)
        expect(item.status).toBe('uploading')
    })

    it('setUploadStatus should update status and optional error', () => {
        const file = new File(['content'], 'test.pdf')
        useDocuments.getState().addToUploadQueue(file)

        useDocuments.getState().setUploadStatus(file, 'error', 'Upload failed')

        const item = useDocuments.getState().uploadQueue[0]
        expect(item.status).toBe('error')
        expect(item.error).toBe('Upload failed')
    })

    it('setUploadStatus should set completed without error', () => {
        const file = new File(['content'], 'test.pdf')
        useDocuments.getState().addToUploadQueue(file)

        useDocuments.getState().setUploadStatus(file, 'completed')

        const item = useDocuments.getState().uploadQueue[0]
        expect(item.status).toBe('completed')
        expect(item.error).toBeUndefined()
    })

    it('removeFromUploadQueue should remove the item', () => {
        const file1 = new File(['a'], 'a.pdf')
        const file2 = new File(['b'], 'b.pdf')
        useDocuments.getState().addToUploadQueue(file1)
        useDocuments.getState().addToUploadQueue(file2)

        useDocuments.getState().removeFromUploadQueue(file1)

        const queue = useDocuments.getState().uploadQueue
        expect(queue).toHaveLength(1)
        expect(queue[0].file).toBe(file2)
    })

    // ─── URL Ingestion ───

    it('setUrlIngesting should toggle the flag', () => {
        useDocuments.getState().setUrlIngesting(true)
        expect(useDocuments.getState().urlIngesting).toBe(true)

        useDocuments.getState().setUrlIngesting(false)
        expect(useDocuments.getState().urlIngesting).toBe(false)
    })
})
