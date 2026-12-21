import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// --- Mocks ---

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn(),
    useFolderTreeQuery: vi.fn(),
}))

vi.mock('@/hooks/mutations/use-document-mutations', () => ({
    useDeleteDocument: vi.fn(() => ({ mutate: vi.fn() })),
    useDownloadDocument: vi.fn(() => ({ mutate: vi.fn() })),
    useUpdateDocument: vi.fn(() => ({ mutateAsync: vi.fn() })),
    useMoveDocument: vi.fn(() => ({ mutate: vi.fn() })),
    useCreateFolder: vi.fn(() => ({ mutateAsync: vi.fn() })),
}))

vi.mock('@/stores/documents-store', () => {
    const useDocuments: any = (selector: any) => {
        const state = {
            selectedFolderId: (globalThis as any).__mockSelectedFolderId ?? null,
            breadcrumbs: [],
            selectFolder: vi.fn(),
        }
        return selector ? selector(state) : state
    }
    return { useDocuments }
})

vi.mock('@/hooks/use-file-attachment', () => ({
    useFileAttachment: () => ({
        attachments: [],
        addFiles: vi.fn(),
        addUrl: vi.fn(),
        removeAttachment: vi.fn(),
        isUploading: false,
    }),
}))

vi.mock('@/hooks/use-export', () => ({
    useExport: () => ({ exportData: vi.fn() }),
}))

vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))

vi.mock('framer-motion', () => ({
    motion: {
        div: ({ children, ...props }: any) => <div {...stripMotionProps(props)}>{children}</div>,
        button: ({ children, ...props }: any) => <button {...stripMotionProps(props)}>{children}</button>,
        aside: ({ children, ...props }: any) => <aside {...stripMotionProps(props)}>{children}</aside>,
    },
    AnimatePresence: ({ children }: any) => <>{children}</>,
}))

function stripMotionProps(props: any) {
    const { whileHover, whileTap, initial, animate, exit, transition, variants, ...rest } = props
    return rest
}

vi.mock('@/components/documents/FolderTree', () => ({
    FolderTree: () => <div data-testid="folder-tree">FolderTree</div>,
}))

vi.mock('@/components/documents/FolderBreadcrumb', () => ({
    FolderBreadcrumb: () => <div data-testid="folder-breadcrumb" />,
}))

vi.mock('@/components/documents/ShareFolderModal', () => ({
    ShareFolderModal: () => null,
}))

vi.mock('@/components/documents/MoveToFolderModal', () => ({
    MoveToFolderModal: () => null,
}))

vi.mock('@/components/shared/export-modal', () => ({
    ExportModal: () => null,
    ExportFormat: {},
}))

vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: () => null,
}))

vi.mock('@/components/chat/attachment-menu', () => ({
    AttachmentMenu: () => <div data-testid="attachment-menu" />,
}))

vi.mock('@/components/chat/attachment-chips', () => ({
    AttachmentChips: () => null,
}))

vi.mock('@/components/ui/empty-state-illustration', () => ({
    EmptyStateIllustration: () => null,
}))

import DocumentsPage from '../../documents/page'
import { useDocumentsQuery, useFolderTreeQuery } from '@/hooks/queries/use-documents-queries'

const mockFolders = [
    { id: 'f1', name: 'Research', parentId: null, documentCount: 3, depth: 0 },
    { id: 'f2', name: 'Reports', parentId: null, documentCount: 5, depth: 0 },
]

const mockDocuments = [
    { id: 'd1', title: 'Doc One', filename: 'doc1.pdf', fileType: 'pdf', fileSize: 1024, status: 'completed', createdAt: '2024-01-01T00:00:00Z', folderId: null },
    { id: 'd2', title: 'Doc Two', filename: 'doc2.pdf', fileType: 'pdf', fileSize: 2048, status: 'completed', createdAt: '2024-01-02T00:00:00Z', folderId: 'f1' },
]

describe('DocumentsPage — Google Drive Layout', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        ;(globalThis as any).__mockSelectedFolderId = null
        ;(useDocumentsQuery as any).mockReturnValue({
            data: mockDocuments,
            isLoading: false,
            refetch: vi.fn(),
        })
        ;(useFolderTreeQuery as any).mockReturnValue({
            data: mockFolders,
            isLoading: false,
            refetch: vi.fn(),
        })
    })

    it('should render full-width without max-w-7xl constraint', () => {
        const { container } = render(<DocumentsPage />)
        const maxWidthEl = container.querySelector('.max-w-7xl')
        expect(maxWidthEl).toBeNull()
    })

    it('should render inline folder cards when at root', () => {
        render(<DocumentsPage />)
        expect(screen.getByText('Research')).toBeInTheDocument()
        expect(screen.getByText('Reports')).toBeInTheDocument()
    })

    it('should hide inline folder cards when inside a folder', () => {
        ;(globalThis as any).__mockSelectedFolderId = 'f1'
        render(<DocumentsPage />)
        // Folder cards should not be visible when inside a folder
        expect(screen.queryByTestId('inline-folder-cards')).toBeNull()
    })

    it('should show item count in toolbar', () => {
        render(<DocumentsPage />)
        // Desktop + mobile both show count — at least one should be present
        const counts = screen.getAllByText(/2 sources/)
        expect(counts.length).toBeGreaterThan(0)
    })

    it('should render "+ New" button in toolbar', () => {
        render(<DocumentsPage />)
        expect(screen.getByText('+ New')).toBeInTheDocument()
    })
})
