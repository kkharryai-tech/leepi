import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { WorkflowResultCard } from '../workflow-result-card'
import type { WorkflowResultResponse } from '@/lib/workflow-api'

describe('WorkflowResultCard', () => {
    it('renders markdown content when no structured data', () => {
        const result: WorkflowResultResponse = {
            status: 'completed',
            result: { content: 'Analysis complete with findings.' },
            structuredData: null,
            stepsCompleted: 2,
            executionTimeMs: 1200,
            format: 'markdown',
        }
        render(<WorkflowResultCard result={result} />)
        expect(screen.getByTestId('markdown-content')).toHaveTextContent('Analysis complete with findings.')
    })

    it('renders only the final generator output from checkpoint data', () => {
        const result: WorkflowResultResponse = {
            status: 'completed',
            result: null,
            structuredData: {
                classify: { category: 'medical', confidence: 0.95 },
                extract: { fields: ['diagnosis', 'medication'] },
                generate_summary: { content: '# Patient Summary\n\nJane Doe has been diagnosed.', format: 'markdown', llm_enhanced: true },
            },
            stepsCompleted: 3,
            executionTimeMs: 800,
        }
        render(<WorkflowResultCard result={result} />)
        // Should show only the generator output, not intermediate steps
        expect(screen.getByTestId('markdown-content')).toHaveTextContent('Patient Summary')
        expect(screen.queryByText(/Step 1: classify/)).not.toBeInTheDocument()
        expect(screen.queryByText(/Step 2: extract/)).not.toBeInTheDocument()
    })

    it('renders checklist items with pass/fail', () => {
        const result: WorkflowResultResponse = {
            status: 'completed',
            result: null,
            structuredData: null,
            stepsCompleted: 3,
            executionTimeMs: 2000,
            format: 'checklist',
            checklistResults: [
                { label: 'Signature present', passed: true },
                { label: 'Date valid', passed: false },
                { label: 'Notarized', passed: true },
            ],
        }
        render(<WorkflowResultCard result={result} />)
        const checklist = screen.getByTestId('checklist-content')
        expect(checklist).toBeInTheDocument()
        expect(screen.getByText('Signature present')).toBeInTheDocument()
        expect(screen.getByText('Date valid')).toBeInTheDocument()
    })

    it('renders download JSON button for structured data', () => {
        // Mock createObjectURL and revokeObjectURL
        const createObjectURL = vi.fn().mockReturnValue('blob:test')
        const revokeObjectURL = vi.fn()
        Object.defineProperty(URL, 'createObjectURL', { value: createObjectURL, writable: true })
        Object.defineProperty(URL, 'revokeObjectURL', { value: revokeObjectURL, writable: true })

        const result: WorkflowResultResponse = {
            status: 'completed',
            result: null,
            structuredData: { entities: ['aspirin', 'ibuprofen'], count: 2 },
            stepsCompleted: 1,
            executionTimeMs: 400,
        }
        render(<WorkflowResultCard result={result} />)
        expect(screen.getByText('Download JSON')).toBeInTheDocument()
    })

    it('renders download TXT button for content', () => {
        const result: WorkflowResultResponse = {
            status: 'completed',
            result: { content: 'Full text output here' },
            structuredData: null,
            stepsCompleted: 1,
            executionTimeMs: 500,
        }
        render(<WorkflowResultCard result={result} />)
        expect(screen.getByText('Download TXT')).toBeInTheDocument()
    })

    it('renders partial results warning', () => {
        const result: WorkflowResultResponse = {
            status: 'failed',
            result: { content: 'Partial output' },
            structuredData: null,
            stepsCompleted: 2,
            executionTimeMs: 900,
            format: 'markdown',
            partialResults: [{ step: 1, data: 'partial' }],
        }
        render(<WorkflowResultCard result={result} />)
        expect(screen.getByRole('alert')).toHaveTextContent(/completed 2 steps before failing/)
    })

    it('shows step count and execution time in footer', () => {
        const result: WorkflowResultResponse = {
            status: 'completed',
            result: { content: 'done' },
            structuredData: null,
            stepsCompleted: 3,
            executionTimeMs: 1500,
        }
        render(<WorkflowResultCard result={result} />)
        expect(screen.getByText(/3 steps completed/)).toBeInTheDocument()
        expect(screen.getByText(/1\.5s/)).toBeInTheDocument()
    })
})
