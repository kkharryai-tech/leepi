/**
 * Tests for WorkflowBuilder layout — sidebar visible on landing/results,
 * hidden on builder view, mobile toggle.
 */
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

/* ─── Module mocks ─── */

vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: vi.fn() }),
    usePathname: () => '/studio',
}))

/* ─── Mock functions ─── */

let mockBuilderState: Record<string, any> = {}
let mockSavedWorkflowsData: any = null
let mockSavedWorkflowsLoading = false
let mockSavedWorkflowsHasNextPage = false
const mockFetchNextPage = vi.fn()
const mockDeleteMutate = vi.fn()

vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: Object.assign(
        (selector?: (s: any) => any) => {
            if (selector) return selector(mockBuilderState)
            return mockBuilderState
        },
        { getState: () => mockBuilderState },
    ),
}))

vi.mock('@/hooks/queries/use-workflows', () => ({
    useSavedWorkflowsQuery: vi.fn(() => ({
        data: mockSavedWorkflowsData,
        isLoading: mockSavedWorkflowsLoading,
        hasNextPage: mockSavedWorkflowsHasNextPage,
        fetchNextPage: mockFetchNextPage,
    })),
    useWorkflowVerticalsQuery: vi.fn(() => ({ data: [], isLoading: false })),
    useWorkflowQuotaQuery: vi.fn(() => ({ data: { remaining: 10, limit: 50, used: 40, month: '2026-02' } })),
}))

vi.mock('@/hooks/mutations/use-workflow-mutations', () => ({
    useDeleteSavedWorkflow: vi.fn(() => ({
        mutate: mockDeleteMutate,
        isPending: false,
    })),
}))

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: () => ({ data: [], isLoading: false }),
}))

vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: () => null,
}))

vi.mock('sonner', () => ({
    toast: { success: vi.fn(), error: vi.fn(), warning: vi.fn(), info: vi.fn() },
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
    Bar: () => null, Pie: ({ children }: any) => <div>{children}</div>,
    Line: () => null, Cell: () => null, XAxis: () => null, YAxis: () => null,
    CartesianGrid: () => null, Tooltip: () => null, Legend: () => null,
}))

const mockGetCustomWorkflow = vi.fn()

const mockGetLatestExecution = vi.fn().mockResolvedValue({ execution: null })

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        generateAndRun: vi.fn(),
        listCustomWorkflows: vi.fn().mockResolvedValue({ items: [], total: 0 }),
        listWorkflows: vi.fn().mockResolvedValue({}),
        getQuota: vi.fn().mockResolvedValue({ remaining: 10, limit: 50, used: 40, month: '2026-02' }),
        getCustomWorkflow: (...args: any[]) => mockGetCustomWorkflow(...args),
        getLatestExecution: (...args: any[]) => mockGetLatestExecution(...args),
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

import { WorkflowBuilder } from '../workflow-builder'

/* ─── Helpers ─── */

function baseBuilderState(overrides: Partial<Record<string, any>> = {}) {
    return {
        view: 'landing' as const,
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
        runConfig: null,
        setView: vi.fn(),
        startRun: vi.fn(),
        showSavedResults: vi.fn(),
        generateAndRun: vi.fn(),
        runAgain: vi.fn(),
        backToLanding: vi.fn(),
        reset: vi.fn(),
        ...overrides,
    }
}

function setSavedWorkflows(
    items: any[] = [],
    total = 0,
    hasMore = false,
) {
    mockSavedWorkflowsData = items.length > 0 || total > 0
        ? { pages: [{ items, total }], pageParams: [1] }
        : null
    mockSavedWorkflowsHasNextPage = hasMore
}

describe('WorkflowBuilder — Layout', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockBuilderState = baseBuilderState()
        setSavedWorkflows([], 0, false)
        mockSavedWorkflowsLoading = false
    })

    it('renders sidebar layout wrapper on landing view', () => {
        render(<WorkflowBuilder />)
        expect(screen.getByTestId('workflow-layout')).toBeInTheDocument()
    })

    it('renders sidebar with "My Creations" on landing view', () => {
        render(<WorkflowBuilder />)
        // Both desktop sidebar and mobile toggle show "My Creations"
        const elements = screen.getAllByText('My Creations')
        expect(elements.length).toBeGreaterThanOrEqual(1)
    })

    it('renders sidebar layout on results view', () => {
        mockBuilderState = baseBuilderState({
            view: 'results',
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
        expect(screen.getByTestId('workflow-layout')).toBeInTheDocument()
    })

    it('renders mobile sidebar toggle on landing view', () => {
        render(<WorkflowBuilder />)
        expect(screen.getByTestId('mobile-sidebar-toggle')).toBeInTheDocument()
    })

    it('mobile toggle shows workflow count badge when workflows exist', () => {
        setSavedWorkflows(
            [{ id: 'wf-1', name: 'test', definition: { name: 'test', steps: [] }, created_at: '', updated_at: '' }],
            1,
        )
        render(<WorkflowBuilder />)
        const toggle = screen.getByTestId('mobile-sidebar-toggle')
        expect(toggle.textContent).toContain('1')
    })

    it('shows landing content when view is "landing"', () => {
        render(<WorkflowBuilder />)
        expect(screen.getByText(/Create/)).toBeInTheDocument()
    })

    it('shows results content when view is "results"', () => {
        mockBuilderState = baseBuilderState({
            view: 'results',
            generateAndRunState: {
                phase: 'generating',
                prompt: 'Test prompt',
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
        expect(screen.getByText('Generating...')).toBeInTheDocument()
    })

    it('fetches full workflow on sidebar click via getCustomWorkflow', async () => {
        const mockStartRun = vi.fn()
        mockBuilderState = baseBuilderState({ startRun: mockStartRun })
        setSavedWorkflows(
            [{ id: 'wf-fetch', name: 'patient_summary', stepCount: 2, vertical: 'healthcare', created_at: '', updated_at: '' }],
            1,
        )
        mockGetCustomWorkflow.mockResolvedValue({
            id: 'wf-fetch',
            name: 'patient_summary',
            description: 'Summarize patient records',
            vertical: 'healthcare',
            definition: { name: 'patient_summary', steps: [{ agent: 'retriever' }, { agent: 'generator' }] },
        })

        render(<WorkflowBuilder />)

        // Click the first sidebar workflow item (desktop sidebar)
        const items = screen.getAllByTestId('sidebar-workflow-item')
        fireEvent.click(items[0])

        await waitFor(() => {
            expect(mockGetCustomWorkflow).toHaveBeenCalledWith('wf-fetch')
        })
        await waitFor(() => {
            expect(mockStartRun).toHaveBeenCalledWith(
                expect.objectContaining({
                    displayName: 'Patient Summary',
                    description: 'Summarize patient records',
                    definition: expect.objectContaining({
                        name: 'patient_summary',
                        steps: expect.arrayContaining([
                            expect.objectContaining({ agent: 'retriever' }),
                        ]),
                    }),
                }),
            )
        })
    })
})
