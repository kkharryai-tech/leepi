import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { FolderTree } from '../FolderTree'
import { useDocuments } from '@/stores/documents-store'
import { useFolderTreeQuery, useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { useCreateFolder, useRenameFolder, useDeleteFolder } from '@/hooks/mutations/use-document-mutations'

// Mock Zustand store (client state: selectedFolderId, selectFolder)
vi.mock('@/stores/documents-store', () => ({
    useDocuments: vi.fn()
}))

// Mock TanStack Query hooks
vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useFolderTreeQuery: vi.fn(),
    useDocumentsQuery: vi.fn(),
}))

vi.mock('@/hooks/mutations/use-document-mutations', () => ({
    useCreateFolder: vi.fn(),
    useRenameFolder: vi.fn(),
    useDeleteFolder: vi.fn(),
}))

// Mock Radix Dialog (JSDOM has no portals)
vi.mock('@/components/ui/dialog', () => ({
    Dialog: ({ open, children }: { open: boolean; children: React.ReactNode }) =>
        open ? <div data-testid="dialog">{children}</div> : null,
    DialogContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DialogHeader: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DialogTitle: ({ children }: { children: React.ReactNode }) => <h2>{children}</h2>,
    DialogDescription: ({ children }: { children: React.ReactNode }) => <p>{children}</p>,
    DialogFooter: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
}))

// Mock Radix DropdownMenu
vi.mock('@/components/ui/dropdown-menu', () => ({
    DropdownMenu: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuTrigger: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuContent: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    DropdownMenuItem: ({ children, onClick }: { children: React.ReactNode; onClick?: () => void }) => (
        <button onClick={onClick}>{children}</button>
    ),
    DropdownMenuSeparator: () => <hr />,
}))

// Mock lucide-react icons to simple spans
vi.mock('lucide-react', () => ({
    Folder: () => <span data-testid="folder-icon" />,
    Plus: () => <span data-testid="plus-icon" />,
    MoreHorizontal: () => <span data-testid="more-icon" />,
    Pencil: () => <span data-testid="pencil-icon" />,
    Trash2: () => <span data-testid="trash-icon" />,
    Share2: () => <span data-testid="share-icon" />,
    FolderInput: () => <span data-testid="folder-input-icon" />,
    Clock: () => <span data-testid="clock-icon" />,
    ChevronRight: () => <span data-testid="chevron-icon" />,
    FileText: () => <span data-testid="file-icon" />,
}))

const mockFolderTree = [
    {
        id: 'folder-1',
        name: 'Work Documents',
        description: null,
        color: null,
        icon: null,
        isDefault: false,
        documentCount: 5,
        createdAt: '2024-01-01T00:00:00Z',
        updatedAt: '2024-01-01T00:00:00Z',
    },
    {
        id: 'folder-2',
        name: 'Personal',
        description: null,
        color: null,
        icon: null,
        isDefault: false,
        documentCount: 0,
        createdAt: '2024-01-02T00:00:00Z',
        updatedAt: '2024-01-02T00:00:00Z',
    },
]

const mockDocuments = [
    { id: 'doc-1', title: 'A', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
    { id: 'doc-2', title: 'B', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
    { id: 'doc-3', title: 'C', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
    { id: 'doc-4', title: 'D', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
    { id: 'doc-5', title: 'E', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
]

describe('FolderTree', () => {
    const mockSelectFolder = vi.fn()
    const mockCreateMutateAsync = vi.fn()
    const mockRenameMutateAsync = vi.fn()
    const mockDeleteMutateAsync = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
        // Zustand client state
        ;(useDocuments as any).mockReturnValue({
            selectedFolderId: null,
            selectFolder: mockSelectFolder,
        })
        // TanStack Query hooks
        ;(useFolderTreeQuery as any).mockReturnValue({ data: mockFolderTree, isLoading: false })
        ;(useDocumentsQuery as any).mockReturnValue({ data: mockDocuments })
        ;(useCreateFolder as any).mockReturnValue({ mutateAsync: mockCreateMutateAsync, isPending: false })
        ;(useRenameFolder as any).mockReturnValue({ mutateAsync: mockRenameMutateAsync })
        ;(useDeleteFolder as any).mockReturnValue({ mutateAsync: mockDeleteMutateAsync })
    })

    // =====================
    // RENDERING TESTS
    // =====================

    it('renders folder tree with folders', () => {
        render(<FolderTree />)
        expect(screen.getByText('Work Documents')).toBeInTheDocument()
        expect(screen.getByText('Personal')).toBeInTheDocument()
    })

    it('renders "All Documents" root node', () => {
        render(<FolderTree />)
        expect(screen.getByText('All Documents')).toBeInTheDocument()
    })

    it('renders "My Folders" section header', () => {
        render(<FolderTree />)
        expect(screen.getByText('My Folders')).toBeInTheDocument()
    })

    it('renders empty state when no folders exist', () => {
        ;(useFolderTreeQuery as any).mockReturnValue({ data: [], isLoading: false })
        render(<FolderTree />)
        expect(screen.getByText('All Documents')).toBeInTheDocument()
        expect(screen.queryByText('My Folders')).not.toBeInTheDocument()
    })

    it('shows loading state when foldersLoading and tree is empty', () => {
        ;(useFolderTreeQuery as any).mockReturnValue({ data: [], isLoading: true })
        render(<FolderTree />)
        expect(screen.queryByText('All Documents')).not.toBeInTheDocument()
    })

    it('renders document count from loaded documents (client-side), not backend documentCount', () => {
        ;(useDocumentsQuery as any).mockReturnValue({
            data: [
                { id: 'doc-1', title: 'A', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
                { id: 'doc-2', title: 'B', folderId: 'folder-1', status: 'completed', createdAt: '2024-01-01' },
                { id: 'doc-3', title: 'C', folderId: 'folder-2', status: 'completed', createdAt: '2024-01-01' },
            ],
        })
        render(<FolderTree />)
        expect(screen.getByText('2')).toBeInTheDocument()
        expect(screen.queryByText('5')).not.toBeInTheDocument()
        expect(screen.getByText('1')).toBeInTheDocument()
    })

    it('does not render document count for folders with zero documents', () => {
        ;(useDocumentsQuery as any).mockReturnValue({ data: [] })
        render(<FolderTree />)
        const countElements = screen.queryAllByText('0')
        expect(countElements.length).toBe(0)
    })

    // =====================
    // CREATE FOLDER DIALOG
    // =====================

    it('opens create dialog when plus button is clicked', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        expect(screen.getByText('Create New Folder')).toBeInTheDocument()
    })

    it('shows correct description for folder creation', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        expect(screen.getByText('Create a new folder to organize your documents')).toBeInTheDocument()
    })

    it('has Create button disabled when folder name is empty', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const createButton = screen.getByRole('button', { name: 'Create' })
        expect(createButton).toBeDisabled()
    })

    it('enables Create button when folder name is entered', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const input = screen.getByPlaceholderText('Folder name')
        await user.type(input, 'New Folder')

        const createButton = screen.getByRole('button', { name: 'Create' })
        expect(createButton).not.toBeDisabled()
    })

    it('calls createFolder mutation with name and null parentId', async () => {
        mockCreateMutateAsync.mockResolvedValue({ id: 'new-1', name: 'New Folder' })
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const input = screen.getByPlaceholderText('Folder name')
        await user.type(input, 'New Folder')

        const createButton = screen.getByRole('button', { name: 'Create' })
        await user.click(createButton)

        await waitFor(() => {
            expect(mockCreateMutateAsync).toHaveBeenCalledWith({ name: 'New Folder', parentId: null })
        })
    })

    it('closes dialog after successful folder creation', async () => {
        mockCreateMutateAsync.mockResolvedValue({ id: 'new-1', name: 'New Folder' })
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const input = screen.getByPlaceholderText('Folder name')
        await user.type(input, 'New Folder')

        const createButton = screen.getByRole('button', { name: 'Create' })
        await user.click(createButton)

        await waitFor(() => {
            expect(screen.queryByText('Create New Folder')).not.toBeInTheDocument()
        })
    })

    it('clears input after successful creation', async () => {
        mockCreateMutateAsync.mockResolvedValue({ id: 'new-1', name: 'New Folder' })
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const input = screen.getByPlaceholderText('Folder name')
        await user.type(input, 'New Folder')

        const createButton = screen.getByRole('button', { name: 'Create' })
        await user.click(createButton)

        await waitFor(() => {
            expect(screen.queryByText('Create New Folder')).not.toBeInTheDocument()
        })

        await user.click(plusButton)
        const newInput = screen.getByPlaceholderText('Folder name')
        expect(newInput).toHaveValue('')
    })

    it('Cancel button closes dialog without creating', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        const plusButton = screen.getByTitle('New Folder')
        await user.click(plusButton)

        const cancelButton = screen.getByRole('button', { name: 'Cancel' })
        await user.click(cancelButton)

        expect(mockCreateMutateAsync).not.toHaveBeenCalled()
        expect(screen.queryByText('Create New Folder')).not.toBeInTheDocument()
    })

    // =====================
    // FOLDER SELECTION
    // =====================

    it('clicking "All Documents" calls selectFolder(null)', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        await user.click(screen.getByText('All Documents'))
        expect(mockSelectFolder).toHaveBeenCalledWith(null)
    })

    it('clicking a folder calls selectFolder with folder id', async () => {
        const user = userEvent.setup()
        render(<FolderTree />)

        await user.click(screen.getByText('Personal'))
        expect(mockSelectFolder).toHaveBeenCalledWith('folder-2')
    })

    it('highlights the selected folder', () => {
        ;(useDocuments as any).mockReturnValue({
            selectedFolderId: 'folder-1',
            selectFolder: mockSelectFolder,
        })
        render(<FolderTree />)
        const folderText = screen.getByText('Work Documents')
        const selectedParent = folderText.closest('[class*="bg-primary"]')
        expect(selectedParent).not.toBeNull()
    })

    it('highlights "All Sources" when no folder is selected (default category)', () => {
        render(<FolderTree />)
        const allSourcesText = screen.getByText('All Sources')
        const selectedParent = allSourcesText.closest('[class*="bg-primary"]')
        expect(selectedParent).not.toBeNull()
    })

    // =====================
    // FOLDER ACTIONS
    // =====================

    it('renders Delete action in dropdown menu', () => {
        render(<FolderTree />)
        const deleteButtons = screen.getAllByRole('button', { name: /Delete/i })
        expect(deleteButtons.length).toBeGreaterThan(0)
    })

    it('renders Rename action in dropdown menu', () => {
        render(<FolderTree />)
        const renameButtons = screen.getAllByRole('button', { name: /Rename/i })
        expect(renameButtons.length).toBeGreaterThan(0)
    })

    it('renders Share action when onShareFolder prop is provided', () => {
        render(<FolderTree onShareFolder={() => {}} />)
        const shareButtons = screen.getAllByRole('button', { name: /Share/i })
        expect(shareButtons.length).toBeGreaterThan(0)
    })

    it('renders Move action when onMoveFolder prop is provided', () => {
        render(<FolderTree onMoveFolder={() => {}} />)
        const moveButtons = screen.getAllByRole('button', { name: /Move/i })
        expect(moveButtons.length).toBeGreaterThan(0)
    })

    // =====================
    // B3: SIDEBAR CATEGORIES
    // =====================

    it('should render "All Sources" category at top', () => {
        render(<FolderTree />)
        expect(screen.getByText('All Sources')).toBeInTheDocument()
    })

    it('should render "Recent" category', () => {
        render(<FolderTree />)
        expect(screen.getByText('Recent')).toBeInTheDocument()
    })

    it('should show doc count badge on All Sources', () => {
        render(<FolderTree />)
        // 5 docs in mockDocuments
        const allSourcesRow = screen.getByText('All Sources').closest('div')
        expect(allSourcesRow).toHaveTextContent('5')
    })
})
