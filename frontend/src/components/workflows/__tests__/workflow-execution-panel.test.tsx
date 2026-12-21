import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { WorkflowExecutionPanel } from '../workflow-execution-panel'
import type { WorkflowInfo, WorkflowResultResponse } from '@/lib/workflow-api'

const MOCK_WORKFLOW: WorkflowInfo = {
    name: 'diagnosis_coder',
    description: 'Assign ICD-10 codes to clinical notes',
    stepNames: ['classify', 'extract', 'generate'],
}

const MOCK_RESULT: WorkflowResultResponse = {
    status: 'completed',
    result: { content: '## Summary\nDiagnosis coded successfully.' },
    structuredData: null,
    stepsCompleted: 3,
    executionTimeMs: 1500,
    format: 'markdown',
}

const MOCK_PARTIAL_RESULT: WorkflowResultResponse = {
    status: 'failed',
    result: { content: 'Partial output' },
    structuredData: null,
    stepsCompleted: 2,
    executionTimeMs: 800,
    partialResults: [{ step: 1, data: 'extracted' }],
}

const DEFAULT_PROPS = {
    workflow: MOCK_WORKFLOW,
    vertical: 'healthcare',
    isExecuting: false,
    currentStep: 0,
    stepsTotal: 0,
    result: null as WorkflowResultResponse | null,
    error: null as string | null,
    quotaRemaining: 5,
    quotaLimit: 10,
    onExecute: vi.fn(),
    onBack: vi.fn(),
}

describe('WorkflowExecutionPanel', () => {
    it('renders workflow name and description', () => {
        render(<WorkflowExecutionPanel {...DEFAULT_PROPS} />)
        expect(screen.getByText('diagnosis coder')).toBeInTheDocument()
        expect(screen.getByText('Assign ICD-10 codes to clinical notes')).toBeInTheDocument()
    })

    it('renders input form', () => {
        render(<WorkflowExecutionPanel {...DEFAULT_PROPS} />)
        expect(screen.getByText('Execute Workflow')).toBeInTheDocument()
        expect(screen.getByLabelText('Query input')).toBeInTheDocument()
    })

    it('submit calls onExecute', () => {
        const onExecute = vi.fn()
        render(<WorkflowExecutionPanel {...DEFAULT_PROPS} onExecute={onExecute} />)

        const queryInput = screen.getByLabelText('Query input')
        fireEvent.change(queryInput, { target: { value: 'Test query' } })
        fireEvent.click(screen.getByText('Execute Workflow'))

        expect(onExecute).toHaveBeenCalledWith('Test query', [])
    })

    it('shows progress steps during execution', () => {
        render(
            <WorkflowExecutionPanel
                {...DEFAULT_PROPS}
                isExecuting={true}
                currentStep={1}
                stepsTotal={3}
            />
        )
        expect(screen.getByRole('progressbar')).toBeInTheDocument()
    })

    it('renders result card on completion', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} result={MOCK_RESULT} />
        )
        expect(screen.getByTestId('markdown-content')).toBeInTheDocument()
    })

    it('shows error message on failure', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} error="LLM provider timeout" />
        )
        expect(screen.getByRole('alert')).toHaveTextContent('LLM provider timeout')
    })

    it('shows partial results on failure', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} result={MOCK_PARTIAL_RESULT} />
        )
        expect(screen.getByRole('alert')).toHaveTextContent(/completed 2 steps before failing/)
    })

    it('back button calls onBack', () => {
        const onBack = vi.fn()
        render(<WorkflowExecutionPanel {...DEFAULT_PROPS} onBack={onBack} />)
        fireEvent.click(screen.getByText(/Back to Studio/))
        expect(onBack).toHaveBeenCalled()
    })

    it('renders active indicator', () => {
        render(<WorkflowExecutionPanel {...DEFAULT_PROPS} />)
        // Both QuotaBadge and ActiveIndicator have role="status"
        const statusElements = screen.getAllByRole('status')
        expect(statusElements.length).toBeGreaterThanOrEqual(2)
        expect(screen.getByText('No active workflows')).toBeInTheDocument()
    })

    it('shows quota exhausted guard when remaining is 0', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} quotaRemaining={0} quotaLimit={3} />
        )
        expect(screen.getByLabelText('quota exhausted')).toBeInTheDocument()
        expect(screen.getByText('Monthly quota exhausted')).toBeInTheDocument()
    })

    it('does not show quota guard when remaining > 0', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} quotaRemaining={5} quotaLimit={10} />
        )
        expect(screen.queryByText('Monthly quota exhausted')).not.toBeInTheDocument()
    })

    it('does not show quota guard for unlimited tier', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} quotaRemaining={-1} quotaLimit={-1} />
        )
        expect(screen.queryByText('Monthly quota exhausted')).not.toBeInTheDocument()
    })

    it('disables form when quota exhausted', () => {
        render(
            <WorkflowExecutionPanel {...DEFAULT_PROPS} quotaRemaining={0} quotaLimit={3} />
        )
        const submitButton = screen.getByText('Execute Workflow')
        expect(submitButton).toBeDisabled()
    })
})
