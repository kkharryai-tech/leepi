/**
 * Tests for DownloadHub — unified export dropdown for workflow results.
 *
 * Covers: trigger rendering, dropdown items, format dispatching,
 * loading states, shared vs authenticated exports, toast feedback.
 */
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

const mockExportPdf = vi.fn()
const mockExportCsv = vi.fn()
const mockExportPptx = vi.fn()
const mockExportSharedPdf = vi.fn()
const mockExportSharedCsv = vi.fn()
const mockExportSharedPptx = vi.fn()

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        exportPdf: (...args: any[]) => mockExportPdf(...args),
        exportCsv: (...args: any[]) => mockExportCsv(...args),
        exportPptx: (...args: any[]) => mockExportPptx(...args),
        exportSharedPdf: (...args: any[]) => mockExportSharedPdf(...args),
        exportSharedCsv: (...args: any[]) => mockExportSharedCsv(...args),
        exportSharedPptx: (...args: any[]) => mockExportSharedPptx(...args),
    },
}))

vi.mock('sonner', () => ({
    toast: { success: vi.fn(), error: vi.fn() },
}))

import { DownloadHub } from '../download-hub'
import { toast } from 'sonner'

describe('DownloadHub', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders nothing when no data and no executionId', () => {
        const { container } = render(
            <DownloadHub hasSections={false} />,
        )
        expect(container.innerHTML).toBe('')
    })

    it('renders trigger button when data is provided', () => {
        render(
            <DownloadHub hasSections={false} data={{ step: 'result' }} />,
        )
        expect(screen.getByTestId('download-hub-trigger')).toBeInTheDocument()
        expect(screen.getByText('Download')).toBeInTheDocument()
    })

    it('opens dropdown on click and shows Plain Text when only data provided', async () => {
        const user = userEvent.setup()
        render(
            <DownloadHub hasSections={false} data={{ step: 'result' }} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))

        expect(screen.getByTestId('download-txt')).toBeInTheDocument()
        expect(screen.queryByTestId('download-pdf')).not.toBeInTheDocument()
    })

    it('shows PDF/CSV/PPTX items when hasSections and executionId provided', async () => {
        const user = userEvent.setup()
        render(
            <DownloadHub
                executionId="exec-123"
                hasSections={true}
                data={{ step: 'result' }}
            />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))

        expect(screen.getByTestId('download-pdf')).toBeInTheDocument()
        expect(screen.getByTestId('download-csv')).toBeInTheDocument()
        expect(screen.getByTestId('download-pptx')).toBeInTheDocument()
        expect(screen.getByTestId('download-txt')).toBeInTheDocument()
    })

    it('calls exportPdf on PDF click', async () => {
        const user = userEvent.setup()
        mockExportPdf.mockResolvedValue(undefined)

        render(
            <DownloadHub executionId="exec-123" hasSections={true} data={{ step: 'result' }} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-pdf'))

        expect(mockExportPdf).toHaveBeenCalledWith('exec-123', expect.stringContaining('.pdf'))
        expect(toast.success).toHaveBeenCalledWith('PDF downloaded')
    })

    it('calls exportCsv on CSV click', async () => {
        const user = userEvent.setup()
        mockExportCsv.mockResolvedValue(undefined)

        render(
            <DownloadHub executionId="exec-123" hasSections={true} data={{ step: 'result' }} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-csv'))

        expect(mockExportCsv).toHaveBeenCalledWith('exec-123', expect.stringContaining('.csv'))
    })

    it('calls exportPptx on PPTX click', async () => {
        const user = userEvent.setup()
        mockExportPptx.mockResolvedValue(undefined)

        render(
            <DownloadHub executionId="exec-123" hasSections={true} data={{ step: 'result' }} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-pptx'))

        expect(mockExportPptx).toHaveBeenCalledWith('exec-123', expect.stringContaining('.pptx'))
    })

    it('shows error toast on export failure', async () => {
        const user = userEvent.setup()
        mockExportPdf.mockRejectedValue(new Error('fail'))

        render(
            <DownloadHub executionId="exec-123" hasSections={true} data={{ step: 'result' }} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-pdf'))

        expect(toast.error).toHaveBeenCalledWith('PDF export failed')
    })

    it('fires onSuccess callback on successful download', async () => {
        const user = userEvent.setup()
        mockExportCsv.mockResolvedValue(undefined)
        const onSuccess = vi.fn()

        render(
            <DownloadHub
                executionId="exec-123"
                hasSections={true}
                data={{ step: 'result' }}
                onSuccess={onSuccess}
            />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-csv'))

        expect(onSuccess).toHaveBeenCalled()
    })

    it('uses shared endpoints when shareToken is provided', async () => {
        const user = userEvent.setup()
        mockExportSharedPdf.mockResolvedValue(undefined)

        render(
            <DownloadHub shareToken="share-abc" hasSections={true} />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-pdf'))

        expect(mockExportSharedPdf).toHaveBeenCalledWith('share-abc', expect.stringContaining('.pdf'))
        expect(mockExportPdf).not.toHaveBeenCalled()
    })

    it('includes workflow name in filename', async () => {
        const user = userEvent.setup()
        mockExportPdf.mockResolvedValue(undefined)

        render(
            <DownloadHub
                executionId="exec-123"
                hasSections={true}
                data={{ step: 'result' }}
                workflowName="patient_summary"
            />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-pdf'))

        expect(mockExportPdf).toHaveBeenCalledWith('exec-123', expect.stringMatching(/patient-summary-.+\.pdf/))
    })

    it('downloads plain text for TXT item', async () => {
        const user = userEvent.setup()

        // Mock blob download infrastructure
        const originalCreateObjectURL = URL.createObjectURL
        const originalRevokeObjectURL = URL.revokeObjectURL
        URL.createObjectURL = vi.fn().mockReturnValue('blob:mock')
        URL.revokeObjectURL = vi.fn()

        render(
            <DownloadHub
                hasSections={false}
                data={{ generator: { content: 'Hello world' } }}
            />,
        )

        await user.click(screen.getByTestId('download-hub-trigger'))
        await user.click(screen.getByTestId('download-txt'))

        expect(toast.success).toHaveBeenCalledWith('TXT downloaded')

        // Cleanup
        URL.createObjectURL = originalCreateObjectURL
        URL.revokeObjectURL = originalRevokeObjectURL
    })
})
