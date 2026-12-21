import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock workflow-api
vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        listCustomWorkflows: vi.fn().mockResolvedValue({ items: [], total: 0 }),
        listWorkflows: vi.fn().mockResolvedValue({}),
        getQuota: vi.fn().mockResolvedValue({ remaining: 10, limit: 50, used: 40, month: '2026-02' }),
    },
}))

// Mock document-selector-modal (imported by builder-landing)
vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: () => null,
}))

// Mock stores
const mockStartRun = vi.fn()
vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: () => ({
        startRun: mockStartRun,
        generateAndRun: vi.fn(),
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
        data: [
            {
                vertical: 'healthcare',
                workflows: [
                    { name: 'patient_summary', description: 'Patient summary', stepNames: ['classify', 'extract', 'generate'] },
                    { name: 'diagnosis_coder', description: 'ICD-10 coding', stepNames: ['classify', 'extract'] },
                    { name: 'lab_interpreter', description: 'Lab results', stepNames: ['extract', 'generate'] },
                    { name: 'medication_review', description: 'Drug review', stepNames: ['extract', 'cross_ref'] },
                    { name: 'discharge_planner', description: 'Discharge planning', stepNames: ['extract', 'generate'] },
                ],
            },
            {
                vertical: 'personal',
                workflows: [
                    { name: 'budget_planner', description: 'Budget planning', stepNames: ['extract', 'generate'] },
                    { name: 'invoice_processor', description: 'Invoice processing', stepNames: ['classify', 'extract', 'generate'] },
                    { name: 'tax_prep', description: 'Tax preparation', stepNames: ['extract', 'generate'] },
                    { name: 'receipt_organizer', description: 'Receipt organizing', stepNames: ['classify', 'extract'] },
                    { name: 'resume_analyzer', description: 'Resume analysis', stepNames: ['extract', 'generate'] },
                ],
            },
            {
                vertical: 'real_estate',
                workflows: [
                    { name: 'contract_review', description: 'Contract review', stepNames: ['classify', 'extract', 'checklist', 'generate'] },
                    { name: 'title_search', description: 'Title search', stepNames: ['extract', 'cross_ref'] },
                    { name: 'closing_checklist', description: 'Closing checklist', stepNames: ['checklist'] },
                    { name: 'lease_analyzer', description: 'Lease analysis', stepNames: ['extract', 'generate'] },
                    { name: 'property_appraisal', description: 'Property appraisal', stepNames: ['extract', 'generate'] },
                ],
            },
            {
                vertical: 'research',
                workflows: [
                    { name: 'literature_review', description: 'Literature review', stepNames: ['retrieve', 'extract', 'generate'] },
                    { name: 'patent_analyzer', description: 'Patent analysis', stepNames: ['extract', 'cross_ref', 'generate'] },
                    { name: 'data_extraction', description: 'Data extraction', stepNames: ['extract', 'generate'] },
                    { name: 'grant_analyzer', description: 'Grant analysis', stepNames: ['extract', 'generate'] },
                    { name: 'methodology_reviewer', description: 'Methodology review', stepNames: ['extract', 'checklist'] },
                ],
            },
            {
                vertical: 'student',
                workflows: [
                    { name: 'study_guide', description: 'Study guide', stepNames: ['retrieve', 'generate'] },
                    { name: 'essay_helper', description: 'Essay helper', stepNames: ['retrieve', 'generate'] },
                    { name: 'quiz_generator', description: 'Quiz generator', stepNames: ['retrieve', 'generate'] },
                    { name: 'note_summarizer', description: 'Note summarizer', stepNames: ['retrieve', 'generate'] },
                    { name: 'citation_checker', description: 'Citation checker', stepNames: ['extract', 'cross_ref'] },
                ],
            },
        ],
        isLoading: false,
    })),
    useWorkflowQuotaQuery: vi.fn(() => ({
        data: { remaining: 10, limit: 50, used: 40, month: '2026-02' },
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
import { HIDDEN_WORKFLOWS, WORKFLOW_TEMPLATES } from '../builder/types'

describe('BuilderLanding — Unified Card UX', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    describe('Hidden workflows', () => {
        it('HIDDEN_WORKFLOWS contains 23 niche/removed workflows (all backend pre-builts hidden)', () => {
            expect(HIDDEN_WORKFLOWS.size).toBe(23)
            expect(HIDDEN_WORKFLOWS.has('diagnosis_coder')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('discharge_planner')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('medication_review')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('title_search')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('closing_checklist')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('lease_analyzer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('property_appraisal')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('methodology_reviewer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('grant_analyzer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('resume_analyzer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('tax_prep')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('lab_interpreter')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('order_reconciler')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('patent_analyzer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('contract_review')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('literature_review')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('essay_outliner')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('citation_formatter')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('receipt_organizer')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('data_extraction')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('patient_summary')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('invoice_processor')).toBe(true)
            expect(HIDDEN_WORKFLOWS.has('budget_planner')).toBe(true)
        })

        it('does not show hidden workflows in the catalog', () => {
            render(<BuilderLanding />)
            // These hidden workflows should NOT appear on the page
            expect(screen.queryByText('Diagnosis Coder')).not.toBeInTheDocument()
            expect(screen.queryByText('Discharge Planner')).not.toBeInTheDocument()
            expect(screen.queryByText('Medication Review')).not.toBeInTheDocument()
            expect(screen.queryByText('Title Search')).not.toBeInTheDocument()
            expect(screen.queryByText('Closing Checklist')).not.toBeInTheDocument()
            expect(screen.queryByText('Lease Analyzer')).not.toBeInTheDocument()
            expect(screen.queryByText('Property Appraisal')).not.toBeInTheDocument()
            expect(screen.queryByText('Methodology Reviewer')).not.toBeInTheDocument()
            expect(screen.queryByText('Grant Analyzer')).not.toBeInTheDocument()
            // Note: Resume Analyzer is a frontend template so it IS visible
            expect(screen.queryByText('Patient Summary')).not.toBeInTheDocument()
            expect(screen.queryByText('Budget Planner')).not.toBeInTheDocument()
            expect(screen.queryByText('Invoice Processor')).not.toBeInTheDocument()
        })

        it('shows nanoApp cards instead of old template cards', () => {
            render(<BuilderLanding />)
            // NanoApp cards should be visible (default tab is nanoApps)
            expect(screen.getByText('Kanban Board')).toBeInTheDocument()
            // Old template-only cards should NOT be on the nanoApps tab
            expect(screen.queryByText('Resume Analyzer')).not.toBeInTheDocument()
        })
    })

    describe('NanoApp type lineup', () => {
        it('renders nanoApp type cards on default tab', () => {
            render(<BuilderLanding />)
            expect(screen.getByText('Kanban Board')).toBeInTheDocument()
            expect(screen.getByText('Bug Tracker')).toBeInTheDocument()
            expect(screen.getByText('Checklist')).toBeInTheDocument()
            expect(screen.getByText('Flashcards')).toBeInTheDocument()
            expect(screen.getByText('Quiz')).toBeInTheDocument()
            expect(screen.getByText('Summary Report')).toBeInTheDocument()
            expect(screen.getByText('Meeting Notes')).toBeInTheDocument()
        })

        it('still exports WORKFLOW_TEMPLATES for backward compat', () => {
            expect(WORKFLOW_TEMPLATES).toHaveLength(12)
        })
    })

    describe('Two-tab layout', () => {
        it('renders Agents and NanoApps tabs', () => {
            render(<BuilderLanding />)
            expect(screen.getByTestId('tab-agents')).toBeInTheDocument()
            expect(screen.getByTestId('tab-nano-apps')).toBeInTheDocument()
        })

        it('shows NanoApps tab as default with app type cards', () => {
            render(<BuilderLanding />)
            const nanoAppsTab = screen.getByTestId('tab-nano-apps')
            // NanoApps tab should be active (has bg-primary class)
            expect(nanoAppsTab).toHaveClass('bg-primary')
            // NanoApp types should be visible
            expect(screen.getByText('Kanban Board')).toBeInTheDocument()
            expect(screen.getByText('Bug Tracker')).toBeInTheDocument()
            expect(screen.getByText('Flashcards')).toBeInTheDocument()
        })

        it('nanoApp cards are clickable', () => {
            render(<BuilderLanding />)
            // Clicking a nanoApp card should not throw
            const kanbanCard = screen.getByText('Kanban Board')
            expect(kanbanCard).toBeInTheDocument()
            fireEvent.click(kanbanCard)
        })
    })

    describe('Consumer-friendly prompt bar', () => {
        it('renders the AI bar with prompt input', () => {
            render(<BuilderLanding />)
            // ChatInput studio variant renders a prompt input (no native placeholder — uses animated overlay)
            const input = screen.getByRole('textbox', { name: /studio prompt/i })
            expect(input).toBeInTheDocument()
            expect(input).not.toBeDisabled()
        })

        it('renders the Generate & Run button', () => {
            render(<BuilderLanding />)
            const button = screen.getByRole('button', { name: /generate & run/i })
            expect(button.textContent).toContain('Generate & Run')
        })
    })
})
