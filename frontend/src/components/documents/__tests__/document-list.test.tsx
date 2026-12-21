import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { DocumentList } from '../document-list'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { useDeleteDocument, useDownloadDocument, useUpdateDocument } from '@/hooks/mutations/use-document-mutations'

// Mock the query/mutation hooks (component no longer uses useDocuments store for server state)
vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn(),
}))

vi.mock('@/hooks/mutations/use-document-mutations', () => ({
    useDeleteDocument: vi.fn(),
    useDownloadDocument: vi.fn(),
    useUpdateDocument: vi.fn(),
}))

// Mock UI components to avoid Radix issues in tests
vi.mock('@/components/ui/dropdown-menu', () => ({
    DropdownMenu: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuTrigger: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuItem: ({ children, onClick }: { children: React.ReactNode, onClick: () => void }) => (
        <button onClick={onClick}>{children}</button>
    ),
}))

describe('DocumentList', () => {
    const mockDeleteMutate = vi.fn()
    const mockDownloadMutate = vi.fn()
    const mockUpdateMutateAsync = vi.fn()

    const mockDocuments = [
        {
            id: '1',
            title: 'Test Document.pdf',
            filename: 'Test Document.pdf',
            fileType: 'pdf',
            fileSize: 1024,
            status: 'completed',
            createdAt: '2023-01-01T00:00:00Z'
        },
        {
            id: '2',
            title: 'Processing.docx',
            filename: 'Processing.docx',
            fileType: 'docx',
            fileSize: 2048,
            status: 'processing',
            createdAt: '2023-01-02T00:00:00Z'
        }
    ]

    beforeEach(() => {
        vi.clearAllMocks()
        ;(useDocumentsQuery as any).mockReturnValue({ data: mockDocuments, isLoading: false })
        ;(useDeleteDocument as any).mockReturnValue({ mutate: mockDeleteMutate })
        ;(useDownloadDocument as any).mockReturnValue({ mutate: mockDownloadMutate })
        ;(useUpdateDocument as any).mockReturnValue({ mutateAsync: mockUpdateMutateAsync })
    })

    it('renders the document list', () => {
        render(<DocumentList />)
        expect(screen.getByText('Test Document.pdf')).toBeInTheDocument()
        expect(screen.getByText('Processing.docx')).toBeInTheDocument()
    })

    it('shows loading state', () => {
        (useDocumentsQuery as any).mockReturnValue({ data: [], isLoading: true })

        render(<DocumentList />)
        expect(screen.getByTestId('loading-skeleton')).toBeInTheDocument()
    })

    it('renders table view by default (viewMode=list)', () => {
        render(<DocumentList />)
        expect(screen.getByRole('table')).toBeInTheDocument()
    })

    it('renders grid view when viewMode is grid', () => {
        render(<DocumentList viewMode="grid" />)
        expect(screen.getByTestId('document-grid')).toBeInTheDocument()
        expect(screen.queryByRole('table')).not.toBeInTheDocument()
    })

    it('renders list view when viewMode is list', () => {
        render(<DocumentList viewMode="list" />)
        expect(screen.getByRole('table')).toBeInTheDocument()
        expect(screen.queryByTestId('document-grid')).not.toBeInTheDocument()
    })

    it('grid view shows document titles', () => {
        render(<DocumentList viewMode="grid" />)
        expect(screen.getByText('Test Document.pdf')).toBeInTheDocument()
        expect(screen.getByText('Processing.docx')).toBeInTheDocument()
    })

    it('should sort documents by name when Name header clicked', () => {
        render(<DocumentList documents={mockDocuments} viewMode="list" />)

        const nameHeader = screen.getByText('Name')
        fireEvent.click(nameHeader)

        // After clicking Name header once, docs should be sorted by name ascending
        const rows = screen.getAllByRole('row').slice(1) // skip header
        expect(rows[0]).toHaveTextContent('Processing.docx')
        expect(rows[1]).toHaveTextContent('Test Document.pdf')
    })

    it('should toggle sort direction on second click', () => {
        render(<DocumentList documents={mockDocuments} viewMode="list" />)

        const nameHeader = screen.getByText('Name')
        fireEvent.click(nameHeader) // asc
        fireEvent.click(nameHeader) // desc

        const rows = screen.getAllByRole('row').slice(1)
        expect(rows[0]).toHaveTextContent('Test Document.pdf')
        expect(rows[1]).toHaveTextContent('Processing.docx')
    })
})
