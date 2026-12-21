/**
 * Tests for GenerateAndRunResults — the inline results view rendered by
 * WorkflowBuilder when `view === 'results'`.
 *
 * GenerateAndRunResults is NOT exported; we test it by rendering the parent
 * WorkflowBuilder with the builder store mocked to return `view: 'results'`
 * and the appropriate `generateAndRunState` phase.
 */
import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

/* ─── Mock functions hoisted above vi.mock calls ─── */

const mockRunAgain = vi.fn()
const mockBackToLanding = vi.fn()
const mockRouterPush = vi.fn()
const mockSetSelectedDocumentIds = vi.fn()

let mockBuilderState: Record<string, any> = {}

/* ─── Module mocks ─── */

vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockRouterPush }),
    usePathname: () => '/studio',
}))

vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: Object.assign(
        (selector?: (s: any) => any) => {
            if (selector) return selector(mockBuilderState)
            return mockBuilderState
        },
        { getState: () => mockBuilderState },
    ),
}))

vi.mock('@/stores/chat-store', () => ({
    useChat: Object.assign(
        () => ({}),
        { getState: () => ({ setSelectedDocumentIds: mockSetSelectedDocumentIds }) },
    ),
}))

vi.mock('@/hooks/queries/use-workflows', () => ({
    useSavedWorkflowsQuery: vi.fn(() => ({
        data: null,
        isLoading: false,
        hasNextPage: false,
        fetchNextPage: vi.fn(),
    })),
    useWorkflowVerticalsQuery: vi.fn(() => ({ data: [], isLoading: false })),
    useWorkflowQuotaQuery: vi.fn(() => ({ data: { remaining: 10, limit: 50, used: 40, month: '2026-02' } })),
}))

vi.mock('@/hooks/mutations/use-workflow-mutations', () => ({
    useDeleteSavedWorkflow: vi.fn(() => ({
        mutate: vi.fn(),
        isPending: false,
    })),
}))

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: () => ({ data: [], isLoading: false }),
}))

vi.mock('sonner', () => ({
    toast: {
        success: vi.fn(),
        error: vi.fn(),
        warning: vi.fn(),
        info: vi.fn(),
    },
}))

vi.mock('react-markdown', () => ({
    default: ({ children }: any) => <div>{children}</div>,
}))

vi.mock('remark-gfm', () => ({ default: () => {} }))

vi.mock('recharts', () => ({
    ResponsiveContainer: ({ children }: any) => <div>{children}</div>,
    BarChart: ({ children }: any) => <div>{children}</div>,
    PieChart: ({ children }: any) => <div>{children}</div>,
    LineChart: ({ children }: any) => <div>{children}</div>,
    Bar: () => null,
    Pie: ({ children }: any) => <div>{children}</div>,
    Line: () => null,
    Cell: () => null,
    XAxis: () => null,
    YAxis: () => null,
    CartesianGrid: () => null,
    Tooltip: () => null,
    Legend: () => null,
}))

vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: () => null,
}))

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        generateAndRun: vi.fn(),
        listCustomWorkflows: vi.fn().mockResolvedValue({ items: [], total: 0 }),
        listWorkflows: vi.fn().mockResolvedValue({}),
        getQuota: vi.fn().mockResolvedValue({ remaining: 10, limit: 50, used: 40, month: '2026-02' }),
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

/* ─── Import component AFTER mocks ─── */

import { WorkflowBuilder } from '../builder/workflow-builder'

/* ─── Helpers ─── */

function defaultBuilderState(overrides: Partial<Record<string, any>> = {}) {
    return {
        view: 'results' as const,
        generateAndRunState: {
            phase: 'generating' as const,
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
        runConfig: null,
        setView: vi.fn(),
        startRun: vi.fn(),
        generateAndRun: vi.fn(),
        runAgain: mockRunAgain,
        backToLanding: mockBackToLanding,
        reset: vi.fn(),
        ...overrides,
    }
}

describe('GenerateAndRunResults', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockBuilderState = defaultBuilderState()
    })

    /* ─── 1. Generating phase ─── */

    it('shows generating spinner when phase is "generating"', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'generating',
                prompt: 'Analyze patient records',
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
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Generating...')).toBeDefined()
        expect(screen.getByText('Analyzing your prompt and building the pipeline')).toBeDefined()
    })

    it('does not show the prompt text during generating phase', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'generating',
                prompt: 'Extract key findings from research papers',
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
        })

        render(<WorkflowBuilder />)
        expect(screen.queryByText('Extract key findings from research papers')).toBeNull()
    })

    /* ─── 2. Running phase ─── */

    it('shows progress bar during running phase', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'running',
                prompt: 'Analyze docs',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: 'Building retrieval pipeline',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 5 },
                resultData: null,
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Running...')).toBeDefined()
        expect(screen.getByText('Step 2 of 5')).toBeDefined()
    })

    it('shows reasoning text during running phase', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'running',
                prompt: 'Analyze docs',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: 'Querying document vectors',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 1, total: 3 },
                resultData: null,
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Querying document vectors')).toBeDefined()
    })

    it('does not show step count when total is 0', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'running',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Running...')).toBeDefined()
        expect(screen.queryByText(/Step \d+ of \d+/)).toBeNull()
    })

    /* ─── 3. Done phase ─── */

    it('shows results on completion with phase="done"', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze records',
                documentIds: ['doc-1'],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 3, total: 3 },
                resultData: {
                    generator: {
                        content: 'Analysis complete. Found 5 key findings.',
                    },
                },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        // ResultDisplay is rendered with the resultData
        expect(screen.getByText('Analysis complete. Found 5 key findings.')).toBeDefined()
    })

    it('shows action buttons when phase is "done"', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 2 },
                resultData: {
                    generator: { content: 'Done.' },
                },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Back')).toBeDefined()
        expect(screen.getByTestId('run-again-button')).toBeDefined()
        expect(screen.getByText('Run Again')).toBeDefined()
    })

    /* ─── 4. Error phase ─── */

    it('shows error message when phase is "error"', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'error',
                prompt: 'Analyze docs',
                documentIds: [],
                definition: null,
                reasoning: '',
                executionId: null,
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: 'LLM rate limit exceeded. Please try again.',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Something went wrong')).toBeDefined()
        expect(screen.getByText('LLM rate limit exceeded. Please try again.')).toBeDefined()
    })

    it('shows action buttons when phase is "error"', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'error',
                prompt: 'Analyze',
                documentIds: [],
                definition: null,
                reasoning: '',
                executionId: null,
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: 'Network error',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Back')).toBeDefined()
        expect(screen.getByTestId('run-again-button')).toBeDefined()
    })

    /* ─── 5. Edit in Canvas removed — canvas no longer exists ─── */

    it('does not show Edit in Canvas button (canvas removed)', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.queryByTestId('edit-in-canvas-button')).toBeNull()
        expect(screen.queryByTestId('edit-canvas-upgrade')).toBeNull()
    })

    /* ─── 6. Back button calls backToLanding ─── */

    it('Back button calls backToLanding store action', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        // There are two Back elements: the header "Back to Studio" and the button "Back"
        const buttons = screen.getAllByText('Back')
        const actionButton = buttons.find(
            (el) => el.tagName === 'BUTTON' && !el.textContent?.includes('Studio'),
        )
        expect(actionButton).toBeDefined()
        fireEvent.click(actionButton!)
        expect(mockBackToLanding).toHaveBeenCalledTimes(1)
    })

    it('"Back to Studio" header link calls backToLanding', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'generating',
                prompt: 'Analyze',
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
        })

        render(<WorkflowBuilder />)
        const backLink = screen.getByText('Back to Studio')
        fireEvent.click(backLink)
        expect(mockBackToLanding).toHaveBeenCalledTimes(1)
    })

    /* ─── 7. Run Again button calls runAgain ─── */

    it('Run Again button calls runAgain store action', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        const btn = screen.getByTestId('run-again-button')
        fireEvent.click(btn)
        expect(mockRunAgain).toHaveBeenCalledTimes(1)
    })

    it('Run Again button works from error phase', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'error',
                prompt: 'Analyze',
                documentIds: [],
                definition: null,
                reasoning: '',
                executionId: null,
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: 'Timeout',
            },
        })

        render(<WorkflowBuilder />)
        const btn = screen.getByTestId('run-again-button')
        fireEvent.click(btn)
        expect(mockRunAgain).toHaveBeenCalledTimes(1)
    })

    /* ─── 8–11. Edit in Canvas tier tests removed — canvas no longer exists ─── */

    /* ─── 12. "Saved as" indicator when customWorkflowId exists ─── */

    it('shows "Saved as" indicator when customWorkflowId and workflowName exist', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze records',
                documentIds: [],
                definition: { name: 'patient_analyzer', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: 'cwf-abc-123',
                workflowName: 'patient_analyzer',
                progress: { current: 3, total: 3 },
                resultData: { generator: { content: 'Results here.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        // The component renders: Saved as "Patient Analyzer" (underscores replaced, Title Case)
        expect(screen.getByText(/Saved as/)).toBeDefined()
        // "Patient Analyzer" appears in both the heading and "Saved as" line
        expect(screen.getAllByText(/Patient Analyzer/).length).toBeGreaterThanOrEqual(1)
    })

    it('does NOT show "Saved as" indicator when customWorkflowId is null', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'test_workflow',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.queryByText(/Saved as/)).toBeNull()
    })

    /* ─── Workflow name display ─── */

    it('displays workflow name in title case with underscores removed', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Analyze',
                documentIds: [],
                definition: { name: 'document_analyzer', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: 'document_analyzer',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        expect(screen.getByText('Document Analyzer')).toBeDefined()
    })

    /* ─── Ask in Chat ─── */

    it('Ask in Chat navigates to /chat with query and pre-selects documents', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: 'Generate study flashcards about Spanish',
                documentIds: ['doc-1', 'doc-2'],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: 'cwf-1',
                workflowName: 'study_flashcards_generator',
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        const btn = screen.getByText('Ask in Chat')
        fireEvent.click(btn)

        // Should pre-select the same documents in chat store
        expect(mockSetSelectedDocumentIds).toHaveBeenCalledWith(['doc-1', 'doc-2'])

        // Should navigate with ?q= containing the prompt
        expect(mockRouterPush).toHaveBeenCalledTimes(1)
        const pushArg = mockRouterPush.mock.calls[0][0] as string
        expect(pushArg).toContain('/chat?q=')
        expect(pushArg).toContain('Generate%20study%20flashcards%20about%20Spanish')
        expect(pushArg).toContain('Study%20Flashcards%20Generator')
    })

    it('Ask in Chat navigates to /chat without query when prompt is empty', () => {
        mockBuilderState = defaultBuilderState({
            generateAndRunState: {
                phase: 'done',
                prompt: '',
                documentIds: [],
                definition: { name: 'test', steps: [] },
                reasoning: '',
                executionId: 'exec-1',
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 2, total: 2 },
                resultData: { generator: { content: 'Done.' } },
                errorMsg: '',
            },
        })

        render(<WorkflowBuilder />)
        const btn = screen.getByText('Ask in Chat')
        fireEvent.click(btn)

        // No documents to pre-select
        expect(mockSetSelectedDocumentIds).not.toHaveBeenCalled()

        // Should navigate to plain /chat
        expect(mockRouterPush).toHaveBeenCalledWith('/chat')
    })

    /* ─── Does not render results view when view is not 'results' ─── */

    it('does not render GenerateAndRunResults when view is "landing"', () => {
        mockBuilderState = defaultBuilderState({ view: 'landing' })
        // BuilderLanding is a separate component that would render
        // We confirm the results-specific "Back to Studio" link is NOT present
        render(<WorkflowBuilder />)
        expect(screen.queryByText('Back to Studio')).toBeNull()
    })
})
