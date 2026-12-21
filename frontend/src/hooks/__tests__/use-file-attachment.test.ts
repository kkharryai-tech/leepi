/**
 * Tests for useFileAttachment hook.
 *
 * Covers: file attachment lifecycle, URL ingestion, removal,
 * upload progress tracking, and document scoping.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useFileAttachment } from '../use-file-attachment'

// Mock TanStack Query mutation hooks (replaces old documents store mock)
const mockUploadMutateAsync = vi.fn()
const mockIngestUrlMutateAsync = vi.fn()
const mockInvalidateQueries = vi.fn()
vi.mock('@/hooks/mutations/use-document-mutations', () => ({
    useUploadDocument: () => ({ mutateAsync: mockUploadMutateAsync }),
    useIngestUrl: () => ({ mutateAsync: mockIngestUrlMutateAsync }),
}))
vi.mock('@tanstack/react-query', async () => {
    const actual = await vi.importActual('@tanstack/react-query')
    return {
        ...actual,
        useQueryClient: () => ({ invalidateQueries: mockInvalidateQueries }),
    }
})
vi.mock('@/lib/api', () => ({
    default: { get: vi.fn().mockResolvedValue({ data: { status: 'processing' } }) },
}))
vi.mock('@/lib/query-keys', () => ({
    queryKeys: { documents: { all: ['documents'] } },
}))

describe('useFileAttachment', () => {
    beforeEach(async () => {
        vi.clearAllMocks()
        mockUploadMutateAsync.mockResolvedValue({ id: 'upload-doc-1' })
        mockIngestUrlMutateAsync.mockResolvedValue({ id: 'doc-123' })
        // Restore api.get mock for polling (clearAllMocks removes implementations)
        const apiMock = (await import('@/lib/api')).default
        ;(apiMock.get as ReturnType<typeof vi.fn>).mockResolvedValue({ data: { status: 'processing' } })
    })

    it('should initialize with empty attachments', () => {
        const { result } = renderHook(() => useFileAttachment())
        expect(result.current.attachments).toEqual([])
        expect(result.current.isUploading).toBe(false)
        expect(result.current.attachmentCount).toBe(0)
    })

    it('should add file attachments and trigger upload', async () => {
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['test'], 'test.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        expect(result.current.attachments).toHaveLength(1)
        expect(result.current.attachments[0].name).toBe('test.pdf')
        expect(result.current.attachments[0].type).toBe('file')
        expect(mockUploadMutateAsync).toHaveBeenCalledWith({ file })
    })

    it('should add multiple files at once', async () => {
        const { result } = renderHook(() => useFileAttachment())

        const files = [
            new File(['a'], 'doc1.pdf', { type: 'application/pdf' }),
            new File(['b'], 'doc2.docx', { type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' }),
        ]
        await act(async () => {
            result.current.addFiles(files)
        })

        expect(result.current.attachments).toHaveLength(2)
        expect(result.current.attachmentCount).toBe(2)
    })

    it('should add URL attachment and trigger ingestion', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://example.com/article')
        })

        expect(result.current.attachments).toHaveLength(1)
        expect(result.current.attachments[0].type).toBe('url')
        expect(result.current.attachments[0].name).toBe('example.com/article')
        expect(result.current.attachments[0].sourceUrl).toBe('https://example.com/article')
        expect(mockIngestUrlMutateAsync).toHaveBeenCalledWith({ url: 'https://example.com/article' })
    })

    it('should detect YouTube URLs', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://www.youtube.com/watch?v=abc123')
        })

        expect(result.current.attachments[0].type).toBe('youtube')
        expect(result.current.attachments[0].name).toContain('youtube.com')
    })

    it('should remove attachment by id', async () => {
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['test'], 'test.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        const attachmentId = result.current.attachments[0].id
        act(() => {
            result.current.removeAttachment(attachmentId)
        })

        expect(result.current.attachments).toHaveLength(0)
    })

    it('should clear all attachments', async () => {
        const { result } = renderHook(() => useFileAttachment())

        const files = [
            new File(['a'], 'doc1.pdf', { type: 'application/pdf' }),
            new File(['b'], 'doc2.pdf', { type: 'application/pdf' }),
        ]
        await act(async () => {
            result.current.addFiles(files)
        })

        expect(result.current.attachments).toHaveLength(2)

        act(() => {
            result.current.clearAttachments()
        })

        expect(result.current.attachments).toHaveLength(0)
    })

    it('should return documentIds for scoping RAG queries', async () => {
        mockIngestUrlMutateAsync.mockResolvedValue({ id: 'doc-456' })
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://example.com')
        })

        expect(result.current.attachedDocumentIds).toContain('doc-456')
    })

    it('should handle URL ingestion failure gracefully', async () => {
        mockIngestUrlMutateAsync.mockResolvedValue(null)
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://bad-url.com')
        })

        // Attachment still added but without documentId
        expect(result.current.attachments).toHaveLength(1)
        expect(result.current.attachments[0].status).toBe('error')
    })

    it('should not add empty or whitespace-only URLs', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('   ')
        })

        expect(result.current.attachments).toHaveLength(0)
        expect(mockIngestUrlMutateAsync).not.toHaveBeenCalled()
    })

    it('should capture documentId from file upload response', async () => {
        mockUploadMutateAsync.mockResolvedValue({ id: 'uploaded-doc-99' })
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['content'], 'report.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        // Wait for mutateAsync promise to resolve
        await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 10))
        })

        expect(result.current.attachedDocumentIds).toContain('uploaded-doc-99')
        expect(result.current.attachments[0].status).toBe('processing')
        expect(result.current.attachments[0].documentId).toBe('uploaded-doc-99')
    })

    it('should set error status on file upload failure', async () => {
        mockUploadMutateAsync.mockRejectedValue(new Error('Upload failed'))
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['content'], 'bad.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        // Wait for mutateAsync promise to reject
        await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 10))
        })

        expect(result.current.attachments[0].status).toBe('error')
        expect(result.current.attachedDocumentIds).toHaveLength(0)
    })

    it('should track hasAttachments correctly', async () => {
        const { result } = renderHook(() => useFileAttachment())

        expect(result.current.hasAttachments).toBe(false)

        const file = new File(['test'], 'test.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        expect(result.current.hasAttachments).toBe(true)
    })

    it('should prepend https:// when URL has no protocol', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('fb.com')
        })

        expect(mockIngestUrlMutateAsync).toHaveBeenCalledWith({ url: 'https://fb.com' })
    })

    it('should preserve existing https:// protocol', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://fb.com')
        })

        expect(mockIngestUrlMutateAsync).toHaveBeenCalledWith({ url: 'https://fb.com' })
    })

    it('should preserve existing http:// protocol', async () => {
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('http://example.com')
        })

        expect(mockIngestUrlMutateAsync).toHaveBeenCalledWith({ url: 'http://example.com' })
    })

    it('should store error message on URL ingestion failure', async () => {
        const error = { response: { data: { detail: 'This website blocked access.' } } }
        mockIngestUrlMutateAsync.mockRejectedValue(error)
        const { result } = renderHook(() => useFileAttachment())

        await act(async () => {
            await result.current.addUrl('https://blocked-site.com')
        })

        expect(result.current.attachments[0].status).toBe('error')
        expect(result.current.attachments[0].errorMessage).toBe('This website blocked access.')
    })

    it('should store error message on file upload failure', async () => {
        const error = { response: { data: { detail: 'Audio uploads are not available on your plan.' } } }
        mockUploadMutateAsync.mockRejectedValue(error)
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['audio'], 'interview.mp3', { type: 'audio/mpeg' })
        await act(async () => {
            result.current.addFiles([file])
        })

        // Wait for mutateAsync promise to reject
        await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 10))
        })

        expect(result.current.attachments[0].status).toBe('error')
        expect(result.current.attachments[0].errorMessage).toBe('Audio uploads are not available on your plan.')
    })

    it('should transition to processing on successful upload with documentId', async () => {
        mockUploadMutateAsync.mockResolvedValue({ id: 'doc-success' })
        const { result } = renderHook(() => useFileAttachment())

        const file = new File(['content'], 'report.pdf', { type: 'application/pdf' })
        await act(async () => {
            result.current.addFiles([file])
        })

        // Wait for upload mutation to resolve → processing status
        await act(async () => {
            await new Promise(resolve => setTimeout(resolve, 50))
        })

        // After mutation resolves, should be processing with documentId set
        expect(result.current.attachments[0].status).toBe('processing')
        expect(result.current.attachments[0].documentId).toBe('doc-success')
        expect(result.current.attachedDocumentIds).toContain('doc-success')
    })
})
