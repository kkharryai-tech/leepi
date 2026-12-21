import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { DocumentUpload } from '../document-upload'
import { useDocuments } from '@/stores/documents-store'
import { useAuth } from '@/stores/auth-store'
import { useUploadLimitsQuery } from '@/hooks/queries/use-documents-queries'
import { useUploadDocument, useIngestUrl } from '@/hooks/mutations/use-document-mutations'

// Mock Zustand store (still used for uploadQueue, urlIngesting)
vi.mock('@/stores/documents-store', () => ({
    useDocuments: vi.fn()
}))

vi.mock('@/stores/auth-store', () => ({
    useAuth: vi.fn(),
}))

// Mock TanStack Query hooks
vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useUploadLimitsQuery: vi.fn(),
}))

vi.mock('@/hooks/mutations/use-document-mutations', () => ({
    useUploadDocument: vi.fn(),
    useIngestUrl: vi.fn(),
}))

const mockPush = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
}))

describe('DocumentUpload', () => {
    const mockUploadMutate = vi.fn()
    const mockIngestUrlMutateAsync = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
        // Default: authenticated user
        ;(useAuth as any).mockReturnValue({
            isAuthenticated: true,
            user: { id: 'u1', name: 'Test', email: 'test@test.com', orgId: 'org1' },
        })
        // Zustand store — client-only state
        ;(useDocuments as any).mockReturnValue({
            uploadQueue: [],
            urlIngesting: false,
        })
        // TanStack Query hooks
        ;(useUploadLimitsQuery as any).mockReturnValue({
            data: { maxFilesPerUpload: 3, maxUploadSizeBytes: 10 * 1024 * 1024, tier: 'Free' },
        })
        ;(useUploadDocument as any).mockReturnValue({ mutate: mockUploadMutate })
        ;(useIngestUrl as any).mockReturnValue({ mutateAsync: mockIngestUrlMutateAsync })
    })

    // ==========================================
    // UNIT TESTS
    // ==========================================

    it('renders the upload area with correct text', () => {
        render(<DocumentUpload />)
        expect(screen.getByText(/drag & drop files, or click to browse/i)).toBeInTheDocument()
        expect(screen.getByText(/documents, images, audio & video/i)).toBeInTheDocument()
    })

    it('renders the dropzone input', () => {
        render(<DocumentUpload />)
        const input = screen.getByTestId('dropzone-input')
        expect(input).toBeInTheDocument()
    })

    it('displays file size limit info', () => {
        render(<DocumentUpload />)
        expect(screen.getByText(/Max 10\.0 MB/i)).toBeInTheDocument()
    })

    // ==========================================
    // USER INTERACTION TESTS
    // ==========================================

    it('calls upload mutation when a PDF file is dropped', async () => {
        render(<DocumentUpload />)

        const file = new File(['dummy content'], 'test.pdf', { type: 'application/pdf' })
        const input = screen.getByTestId('dropzone-input')

        Object.defineProperty(input, 'files', { value: [file] })
        fireEvent.change(input)

        await waitFor(() => {
            expect(mockUploadMutate).toHaveBeenCalledWith({ file })
        })
    })

    it('calls upload mutation for multiple files', async () => {
        render(<DocumentUpload />)

        const file1 = new File(['content1'], 'test1.pdf', { type: 'application/pdf' })
        const file2 = new File(['content2'], 'test2.docx', {
            type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        })
        const input = screen.getByTestId('dropzone-input')

        Object.defineProperty(input, 'files', { value: [file1, file2] })
        fireEvent.change(input)

        await waitFor(() => {
            expect(mockUploadMutate).toHaveBeenCalledTimes(2)
            expect(mockUploadMutate).toHaveBeenCalledWith({ file: file1 })
            expect(mockUploadMutate).toHaveBeenCalledWith({ file: file2 })
        })
    })

    // ==========================================
    // WIDGET TESTS (Progress & Queue)
    // ==========================================

    it('displays upload progress with percentage', () => {
        (useDocuments as any).mockReturnValue({
            uploadQueue: [{
                file: { name: 'test.pdf', size: 1024 },
                progress: 50,
                status: 'uploading'
            }],
            urlIngesting: false,
        })

        render(<DocumentUpload />)
        expect(screen.getByText('test.pdf')).toBeInTheDocument()
        expect(screen.getByText('50%')).toBeInTheDocument()
    })

    it('displays file size in queue', () => {
        (useDocuments as any).mockReturnValue({
            uploadQueue: [{
                file: { name: 'large.pdf', size: 5 * 1024 * 1024 },
                progress: 25,
                status: 'uploading'
            }],
            urlIngesting: false,
        })

        render(<DocumentUpload />)
        expect(screen.getByText('5.0 MB')).toBeInTheDocument()
    })

    it('shows completed status with checkmark', () => {
        (useDocuments as any).mockReturnValue({
            uploadQueue: [{
                file: { name: 'done.pdf', size: 1024 },
                progress: 100,
                status: 'completed'
            }],
            urlIngesting: false,
        })

        render(<DocumentUpload />)
        expect(screen.getByText('done.pdf')).toBeInTheDocument()
    })

    it('shows error status for failed uploads', () => {
        (useDocuments as any).mockReturnValue({
            uploadQueue: [{
                file: { name: 'failed.pdf', size: 1024 },
                progress: 30,
                status: 'error',
                error: 'Upload failed'
            }],
            urlIngesting: false,
        })

        render(<DocumentUpload />)
        expect(screen.getByText('failed.pdf')).toBeInTheDocument()
    })

    it('shows active upload count', () => {
        (useDocuments as any).mockReturnValue({
            uploadQueue: [
                { file: { name: 'file1.pdf', size: 1024 }, progress: 50, status: 'uploading' },
                { file: { name: 'file2.pdf', size: 1024 }, progress: 25, status: 'uploading' }
            ],
            urlIngesting: false,
        })

        render(<DocumentUpload />)
        expect(screen.getByText(/Uploading 2 file\(s\)/i)).toBeInTheDocument()
    })

    // ==========================================
    // UI/UX TESTS
    // ==========================================

    it('applies correct styles to dropzone container', () => {
        render(<DocumentUpload />)
        const dropzone = screen.getByText(/drag & drop/i).closest('div[class*="border-dashed"]')
        expect(dropzone).toHaveClass('border-dashed', 'rounded-xl')
    })

    // ==========================================
    // ANON BLOCK CTA TESTS
    // ==========================================

    it('shows sign-up CTA when not authenticated', () => {
        ;(useAuth as any).mockReturnValue({ isAuthenticated: false, user: null })
        render(<DocumentUpload />)
        expect(screen.getByText(/sign up free to upload sources/i)).toBeInTheDocument()
        expect(screen.getByText(/create free account/i)).toBeInTheDocument()
        expect(screen.queryByTestId('dropzone-input')).not.toBeInTheDocument()
    })

    it('navigates to register on CTA click', () => {
        ;(useAuth as any).mockReturnValue({ isAuthenticated: false, user: null })
        render(<DocumentUpload />)
        fireEvent.click(screen.getByText(/create free account/i))
        expect(mockPush).toHaveBeenCalledWith('/register')
    })

    it('navigates to login on sign-in click', () => {
        ;(useAuth as any).mockReturnValue({ isAuthenticated: false, user: null })
        render(<DocumentUpload />)
        fireEvent.click(screen.getByText(/sign in/i))
        expect(mockPush).toHaveBeenCalledWith('/login')
    })
})
