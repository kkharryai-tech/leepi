import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ExportModal, ExportFormat } from '../export-modal'

describe('ExportModal', () => {
    const mockOnClose = vi.fn()
    const mockOnExport = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
        mockOnExport.mockResolvedValue(undefined)
    })

    // ==========================================
    // UNIT TESTS
    // ==========================================

    it('renders with title and description', () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
                title="Test Export"
                description="Test description"
            />
        )
        expect(screen.getByText('Test Export')).toBeInTheDocument()
        expect(screen.getByText('Test description')).toBeInTheDocument()
    })

    it('renders all format options', () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )
        expect(screen.getByText('CSV')).toBeInTheDocument()
        expect(screen.getByText('PDF')).toBeInTheDocument()
        expect(screen.getByText('JSON')).toBeInTheDocument()
    })

    it('renders only specified formats', () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
                availableFormats={['csv', 'pdf']}
            />
        )
        expect(screen.getByText('CSV')).toBeInTheDocument()
        expect(screen.getByText('PDF')).toBeInTheDocument()
        expect(screen.queryByText('JSON')).not.toBeInTheDocument()
    })

    // ==========================================
    // USER INTERACTION TESTS
    // ==========================================

    it('selects format on click', async () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const pdfOption = screen.getByText('PDF').closest('button')
        fireEvent.click(pdfOption!)

        const exportButton = screen.getByRole('button', { name: /export/i })
        fireEvent.click(exportButton)

        await waitFor(() => {
            expect(mockOnExport).toHaveBeenCalledWith('pdf')
        })
    })

    it('calls onClose when cancel is clicked', () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const cancelButton = screen.getByRole('button', { name: /cancel/i })
        fireEvent.click(cancelButton)

        expect(mockOnClose).toHaveBeenCalled()
    })

    it('defaults to CSV format', async () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const exportButton = screen.getByRole('button', { name: /export/i })
        fireEvent.click(exportButton)

        await waitFor(() => {
            expect(mockOnExport).toHaveBeenCalledWith('csv')
        })
    })

    // ==========================================
    // WIDGET TESTS
    // ==========================================

    it('shows loading state during export', async () => {
        mockOnExport.mockImplementation(() => new Promise(resolve => setTimeout(resolve, 100)))

        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const exportButton = screen.getByRole('button', { name: /export/i })
        fireEvent.click(exportButton)

        expect(await screen.findByText(/exporting/i)).toBeInTheDocument()
    })

    it('closes modal after successful export', async () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const exportButton = screen.getByRole('button', { name: /export/i })
        fireEvent.click(exportButton)

        await waitFor(() => {
            expect(mockOnClose).toHaveBeenCalled()
        })
    })

    // ==========================================
    // UI/UX TESTS
    // ==========================================

    it('applies correct styling to selected format', () => {
        render(
            <ExportModal
                isOpen={true}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        const csvOption = screen.getByText('CSV').closest('button')
        expect(csvOption).toHaveClass('border-primary')
    })

    it('does not render when closed', () => {
        render(
            <ExportModal
                isOpen={false}
                onClose={mockOnClose}
                onExport={mockOnExport}
            />
        )

        expect(screen.queryByText('Export Data')).not.toBeInTheDocument()
    })
})
