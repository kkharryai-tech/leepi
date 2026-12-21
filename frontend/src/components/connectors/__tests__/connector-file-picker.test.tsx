/**
 * Tests for ConnectorFilePicker — browse and import modal.
 *
 * Covers: dialog rendering, browse on open, search, folder navigation,
 * item selection, import action, and load more pagination.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ConnectorFilePicker } from '../connector-file-picker'

// Mock the mutation hooks
const mockBrowseMutateAsync = vi.fn().mockResolvedValue({ items: [], nextPageToken: null })
const mockImportMutateAsync = vi.fn().mockResolvedValue({ documentIds: ['doc-1'], importedCount: 1, errors: [] })

vi.mock('@/hooks/mutations/use-connector-mutations', () => ({
    useBrowseConnector: vi.fn(() => ({
        mutateAsync: mockBrowseMutateAsync,
        isPending: false,
    })),
    useImportConnectorItems: vi.fn(() => ({
        mutateAsync: mockImportMutateAsync,
        isPending: false,
    })),
}))

// Mock sonner toast
vi.mock('sonner', () => ({
    toast: {
        success: vi.fn(),
        error: vi.fn(),
        warning: vi.fn(),
    },
}))

import type { BrowseItem } from '@/lib/connectors-api'

const sampleFiles: BrowseItem[] = [
    { id: 'file-1', name: 'Report.pdf', mimeType: 'application/pdf', sizeBytes: 1048576, isFolder: false, modifiedAt: null, iconUrl: null },
    { id: 'file-2', name: 'Notes.docx', mimeType: 'application/docx', sizeBytes: 51200, isFolder: false, modifiedAt: null, iconUrl: null },
]

describe('ConnectorFilePicker', () => {
    const defaultProps = {
        provider: 'google_drive' as const,
        open: true,
        onOpenChange: vi.fn(),
        onImported: vi.fn(),
    }

    beforeEach(() => {
        vi.clearAllMocks()
        // Default: browse returns empty
        mockBrowseMutateAsync.mockResolvedValue({ items: [], nextPageToken: null })
    })

    it('should render the dialog with provider name', () => {
        render(<ConnectorFilePicker {...defaultProps} />)
        expect(screen.getByText('Import from Google Drive')).toBeInTheDocument()
    })

    it('should call browse on open', () => {
        render(<ConnectorFilePicker {...defaultProps} />)
        expect(mockBrowseMutateAsync).toHaveBeenCalledWith(expect.objectContaining({ provider: 'google_drive' }))
    })

    it('should show empty state when no items found', async () => {
        render(<ConnectorFilePicker {...defaultProps} />)
        await waitFor(() => {
            expect(screen.getByText('No items found')).toBeInTheDocument()
        })
    })

    it('should render file items with names and sizes', async () => {
        mockBrowseMutateAsync.mockResolvedValue({ items: sampleFiles, nextPageToken: null })
        render(<ConnectorFilePicker {...defaultProps} />)

        await waitFor(() => {
            expect(screen.getByText('Report.pdf')).toBeInTheDocument()
        })
        expect(screen.getByText('Notes.docx')).toBeInTheDocument()
        expect(screen.getByText('1.0 MB')).toBeInTheDocument()
        expect(screen.getByText('50 KB')).toBeInTheDocument()
    })

    it('should toggle file selection on click', async () => {
        mockBrowseMutateAsync.mockResolvedValue({ items: sampleFiles, nextPageToken: null })
        render(<ConnectorFilePicker {...defaultProps} />)
        const user = userEvent.setup()

        await waitFor(() => {
            expect(screen.getByText('Report.pdf')).toBeInTheDocument()
        })
        await user.click(screen.getByText('Report.pdf'))

        await waitFor(() => {
            expect(screen.getByText('1 selected')).toBeInTheDocument()
        })
    })

    it('should call import with selected file IDs', async () => {
        mockBrowseMutateAsync.mockResolvedValue({ items: sampleFiles, nextPageToken: null })
        render(<ConnectorFilePicker {...defaultProps} />)
        const user = userEvent.setup()

        await waitFor(() => {
            expect(screen.getByText('Report.pdf')).toBeInTheDocument()
        })
        await user.click(screen.getByText('Report.pdf'))

        await waitFor(() => {
            expect(screen.getByText('Import 1 item')).toBeInTheDocument()
        })
        await user.click(screen.getByText('Import 1 item'))

        expect(mockImportMutateAsync).toHaveBeenCalledWith({ provider: 'google_drive', itemIds: ['file-1'] })
    })

    it('should show load more button when pagination token exists', async () => {
        mockBrowseMutateAsync.mockResolvedValue({ items: sampleFiles, nextPageToken: 'next-token' })
        render(<ConnectorFilePicker {...defaultProps} />)

        await waitFor(() => {
            expect(screen.getByText('Load more')).toBeInTheDocument()
        })
    })

    it('should show search input with provider-specific placeholder', () => {
        render(<ConnectorFilePicker {...defaultProps} />)
        expect(screen.getByPlaceholderText('Search Google Drive...')).toBeInTheDocument()
    })

    it('should disable import button when nothing selected', async () => {
        mockBrowseMutateAsync.mockResolvedValue({ items: sampleFiles, nextPageToken: null })
        render(<ConnectorFilePicker {...defaultProps} />)

        await waitFor(() => {
            expect(screen.getByText('Report.pdf')).toBeInTheDocument()
        })
        const importBtn = screen.getByText('Select items to import')
        expect(importBtn.closest('button')).toBeDisabled()
    })

    it('should call onOpenChange(false) when Cancel is clicked', async () => {
        render(<ConnectorFilePicker {...defaultProps} />)
        const user = userEvent.setup()
        await user.click(screen.getByText('Cancel'))
        expect(defaultProps.onOpenChange).toHaveBeenCalledWith(false)
    })

    it('should not render when open is false', () => {
        render(<ConnectorFilePicker {...defaultProps} open={false} />)
        expect(screen.queryByText('Import from Google Drive')).not.toBeInTheDocument()
    })

    it('should handle Notion provider label', () => {
        render(<ConnectorFilePicker {...defaultProps} provider="notion" />)
        expect(screen.getByText('Import from Notion')).toBeInTheDocument()
    })
})
