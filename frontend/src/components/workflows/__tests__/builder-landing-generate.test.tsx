import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock workflow-api before importing the component
const mockGenerateAndRun = vi.fn()
const mockListCustomWorkflows = vi.fn().mockResolvedValue({ items: [], total: 0 })

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        generateAndRun: (...args: any[]) => mockGenerateAndRun(...args),
        listCustomWorkflows: (...args: any[]) => mockListCustomWorkflows(...args),
        listWorkflows: vi.fn().mockResolvedValue({}),
        getQuota: vi.fn().mockResolvedValue({ remaining: 10, limit: 50, used: 40, month: '2026-02' }),
    },
}))

// Mock document-selector-modal (imported by builder-landing)
vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: () => null,
}))

// Mock stores
const mockGenerateAndRunAction = vi.fn()
vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: () => ({
        generateAndRun: mockGenerateAndRunAction,
        generateAndRunState: {
            phase: 'idle',
            prompt: '',
            documentIds: [],
            definition: null,
            reasoning: '',
            executionId: null,
            customWorkflowId: null,
            workflowName: null,
            progress: { current: 0, total: 0 },
            resultData: null,
            errorMsg: '',
        },
    }),
}))

vi.mock('@/hooks/queries/use-workflows', () => ({
    useWorkflowVerticalsQuery: vi.fn(() => ({
        data: [],
        isLoading: false,
    })),
    useWorkflowQuotaQuery: vi.fn(() => ({
        data: { remaining: 10, limit: 50, used: 40, month: '2026-02' },
    })),
}))

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: () => ({
        data: [
            { id: 'doc-1', title: 'Test Doc', status: 'completed' },
        ],
        isLoading: false,
    }),
}))

// Mock sonner
const mockToastSuccess = vi.fn()
const mockToastError = vi.fn()
vi.mock('sonner', () => ({
    toast: {
        success: (...args: any[]) => mockToastSuccess(...args),
        error: (...args: any[]) => mockToastError(...args),
        warning: vi.fn(),
    },
}))

vi.mock('@/hooks/queries/use-connectors', () => ({
    useConnectorProvidersQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

vi.mock('@/hooks/use-file-attachment', () => ({
    useFileAttachment: () => ({
        attachments: [],
        addFiles: vi.fn(),
        addUrl: vi.fn(),
        removeAttachment: vi.fn(),
        clearAttachments: vi.fn(),
        attachedDocumentIds: [],
        isUploading: false,
        hasAttachments: false,
        attachmentCount: 0,
    }),
}))

// Import component after mocks
import { BuilderLanding } from '../builder/builder-landing'

describe('BuilderLanding — AI Prompt Bar', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders prompt input enabled (not disabled)', () => {
        render(<BuilderLanding />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        expect(input).not.toBeDisabled()
    })

    it('generate button disabled when prompt is empty', () => {
        render(<BuilderLanding />)
        const button = screen.getByRole('button', { name: /generate & run/i })
        expect(button).toBeDisabled()
    })

    it('generate button enabled when prompt has text', () => {
        render(<BuilderLanding />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        fireEvent.change(input, { target: { value: 'Analyze patient records' } })
        const button = screen.getByRole('button', { name: /generate & run/i })
        expect(button).not.toBeDisabled()
    })

    it('calls generateAndRun store action on submit', async () => {
        render(<BuilderLanding />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        fireEvent.change(input, { target: { value: 'Analyze patient records' } })
        fireEvent.click(screen.getByRole('button', { name: /generate & run/i }))

        await waitFor(() => {
            expect(mockGenerateAndRunAction).toHaveBeenCalledWith(
                'Analyze patient records',
                ['doc-1'], // defaults to all docs when none selected
            )
        })
    })

    it('calls generateAndRun on Enter key press', async () => {
        render(<BuilderLanding />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        fireEvent.change(input, { target: { value: 'Analyze docs' } })
        fireEvent.keyDown(input, { key: 'Enter' })

        await waitFor(() => {
            expect(mockGenerateAndRunAction).toHaveBeenCalled()
        })
    })

    it('button text says Generate & Run', () => {
        render(<BuilderLanding />)
        const button = screen.getByRole('button', { name: /generate & run/i })
        expect(button.textContent).toContain('Generate & Run')
    })
})
