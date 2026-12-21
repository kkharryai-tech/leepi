/**
 * Tests for WorkflowHistoryDetail — status display, share/revoke controls,
 * export buttons, and error rendering.
 */
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// ─── Mocks ───

const mockCreateShare = vi.fn()
const mockRevokeShare = vi.fn()
const mockExportPdf = vi.fn()
const mockExportCsv = vi.fn()
const mockExportPptx = vi.fn()

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        createShare: (...args: any[]) => mockCreateShare(...args),
        revokeShare: (...args: any[]) => mockRevokeShare(...args),
        exportPdf: (...args: any[]) => mockExportPdf(...args),
        exportCsv: (...args: any[]) => mockExportCsv(...args),
        exportPptx: (...args: any[]) => mockExportPptx(...args),
    },
}))

vi.mock('sonner', () => ({
    toast: { success: vi.fn(), error: vi.fn() },
}))

vi.mock('../workflow-progress-steps', () => ({
    WorkflowProgressSteps: () => <div data-testid="progress-steps" />,
}))

vi.mock('../smart-card-renderer', () => ({
    SmartCardRenderer: ({ sections }: any) => (
        <div data-testid="smart-card">{sections.length} sections</div>
    ),
}))

vi.mock('react-markdown', () => ({
    default: ({ children }: any) => <div data-testid="markdown">{children}</div>,
}))

vi.mock('remark-gfm', () => ({
    default: () => {},
}))

vi.mock('@/hooks/use-hotkey', () => ({
    useHotkey: () => {},
    formatShortcut: (key: string) => key,
}))

vi.mock('@/components/ui/shortcut-tooltip', () => ({
    ShortcutTooltip: ({ children }: any) => <>{children}</>,
}))

vi.mock('@/components/ui/confetti-burst', () => ({
    useConfetti: () => ({ fire: vi.fn(), ConfettiComponent: () => null }),
}))

vi.mock('../download-hub', () => ({
    DownloadHub: (props: any) => (
        <div data-testid="download-hub" data-execution-id={props.executionId} data-has-sections={String(props.hasSections)}>
            DownloadHub
        </div>
    ),
}))

import { WorkflowHistoryDetail } from '../workflow-history-detail'
import { toast } from 'sonner'

// Note: jsdom natively implements navigator.clipboard.writeText — cannot reliably spy on it.
// Clipboard write is verified implicitly via toast.success('Share link copied to clipboard').

const baseExecution = {
    id: 'exec-123-abcdefgh',
    workflowId: 'wf-1',
    workflowName: 'patient_summary',
    vertical: 'healthcare',
    status: 'completed' as const,
    stepsCompleted: 3,
    stepsTotal: 3,
    executionTimeMs: 12500,
    createdAt: '2026-02-20T10:00:00Z',
    updatedAt: '2026-02-20T10:00:12Z',
    checkpointState: null as any,
    errorMessage: null as string | null,
}

describe('WorkflowHistoryDetail', () => {
    beforeEach(() => {
        vi.restoreAllMocks()
    })

    // ─── Display ───

    it('should render workflow name and status badge', () => {
        render(<WorkflowHistoryDetail execution={baseExecution} />)

        expect(screen.getByText('patient summary')).toBeInTheDocument()
        expect(screen.getByText('Done')).toBeInTheDocument()
    })

    it('should render error message when present', () => {
        render(
            <WorkflowHistoryDetail
                execution={{ ...baseExecution, status: 'failed', errorMessage: 'Step 2 failed' }}
            />,
        )

        expect(screen.getByRole('alert')).toHaveTextContent('Step 2 failed')
    })

    it('should render SmartCardRenderer when structured sections exist', () => {
        const exec = {
            ...baseExecution,
            checkpointState: {
                generator: {
                    structuredSections: [
                        { type: 'header', data: { title: 'Summary' } },
                        { type: 'text', data: { content: 'Hello' } },
                    ],
                },
            },
        }
        render(<WorkflowHistoryDetail execution={exec} />)

        expect(screen.getByTestId('smart-card')).toHaveTextContent('2 sections')
    })

    it('should render legacy markdown when no structured sections', () => {
        const exec = {
            ...baseExecution,
            checkpointState: {
                generator: { content: '## Final Analysis\n\nGood results.' },
            },
        }
        render(<WorkflowHistoryDetail execution={exec} />)

        expect(screen.getByTestId('markdown')).toBeInTheDocument()
    })

    it('should show execution metadata', () => {
        render(<WorkflowHistoryDetail execution={baseExecution} />)

        expect(screen.getByText(/Report ID: exec-123/)).toBeInTheDocument()
        expect(screen.getByText(/Duration: 12.5s/)).toBeInTheDocument()
        expect(screen.getByText('Steps: 3/3')).toBeInTheDocument()
    })

    // ─── Share Flow ───

    it('should show Share button when completed and no active share', () => {
        render(<WorkflowHistoryDetail execution={baseExecution} />)

        expect(screen.getByText('Share')).toBeInTheDocument()
    })

    it('should not show Share button when not completed', () => {
        render(
            <WorkflowHistoryDetail execution={{ ...baseExecution, status: 'running' }} />,
        )

        expect(screen.queryByText('Share')).not.toBeInTheDocument()
    })

    it('should call createShare and copy URL on Share click', async () => {
        const user = userEvent.setup()
        mockCreateShare.mockResolvedValue({
            shareUrl: 'https://leepi.ai/share/abc',
            token: 'abc',
            accessCount: 0,
        })

        render(<WorkflowHistoryDetail execution={baseExecution} />)
        await user.click(screen.getByText('Share'))

        expect(mockCreateShare).toHaveBeenCalledWith('exec-123-abcdefgh')
        // clipboard.writeText verified implicitly — toast.success only fires after successful write
        expect(toast.success).toHaveBeenCalledWith('Link copied!', { description: 'Anyone with this link can view your report.' })
    })

    it('should show Copy Link and Revoke buttons after sharing', async () => {
        const user = userEvent.setup()
        mockCreateShare.mockResolvedValue({
            shareUrl: 'https://leepi.ai/share/abc',
            token: 'abc',
            accessCount: 5,
        })

        render(<WorkflowHistoryDetail execution={baseExecution} />)
        await user.click(screen.getByText('Share'))

        expect(screen.getByText('Copy Link')).toBeInTheDocument()
        expect(screen.getByText('Revoke')).toBeInTheDocument()
        expect(screen.getByText('5 views')).toBeInTheDocument()
    })

    it('should call revokeShare on Revoke click', async () => {
        const user = userEvent.setup()
        mockCreateShare.mockResolvedValue({
            shareUrl: 'https://leepi.ai/share/abc',
            token: 'abc',
            accessCount: 0,
        })
        mockRevokeShare.mockResolvedValue(undefined)

        render(<WorkflowHistoryDetail execution={baseExecution} />)
        await user.click(screen.getByText('Share'))
        await user.click(screen.getByText('Revoke'))

        expect(mockRevokeShare).toHaveBeenCalledWith('exec-123-abcdefgh')
        expect(toast.success).toHaveBeenCalledWith('Share link revoked')
    })

    it('should show error toast on share failure', async () => {
        const user = userEvent.setup()
        mockCreateShare.mockRejectedValue(new Error('fail'))

        render(<WorkflowHistoryDetail execution={baseExecution} />)
        await user.click(screen.getByText('Share'))

        expect(toast.error).toHaveBeenCalledWith('Failed to create share link')
    })

    // ─── Export Flow (DownloadHub integration) ───

    it('should render DownloadHub when completed', () => {
        render(<WorkflowHistoryDetail execution={{ ...baseExecution, checkpointState: { data: 'x' } }} />)

        expect(screen.getByTestId('download-hub')).toBeInTheDocument()
    })

    it('should pass hasSections=true to DownloadHub when structured output exists', () => {
        const exec = {
            ...baseExecution,
            checkpointState: {
                generator: {
                    structuredSections: [{ type: 'text', data: {} }],
                },
            },
        }
        render(<WorkflowHistoryDetail execution={exec} />)

        expect(screen.getByTestId('download-hub')).toHaveAttribute('data-has-sections', 'true')
    })

    it('should pass hasSections=false to DownloadHub when no structured output', () => {
        render(<WorkflowHistoryDetail execution={{ ...baseExecution, checkpointState: { data: 'x' } }} />)

        expect(screen.getByTestId('download-hub')).toHaveAttribute('data-has-sections', 'false')
    })

    it('should not render DownloadHub when not completed', () => {
        render(
            <WorkflowHistoryDetail execution={{ ...baseExecution, status: 'running' }} />,
        )

        expect(screen.queryByTestId('download-hub')).not.toBeInTheDocument()
    })
})
