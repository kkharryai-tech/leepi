import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { WorkflowSelector } from '../workflow-selector'
import type { VerticalWithWorkflows } from '@/lib/workflow-api'

const MOCK_VERTICALS: VerticalWithWorkflows[] = [
    {
        vertical: 'healthcare',
        workflows: [
            { name: 'diagnosis_coder', description: 'Assign ICD-10 codes' },
            { name: 'patient_summary', description: 'Summarize patient records' },
        ],
    },
    {
        vertical: 'student',
        workflows: [
            { name: 'flashcard_generator', description: 'Generate study flashcards' },
        ],
    },
    {
        vertical: 'research',
        workflows: [],
    },
]

describe('WorkflowSelector', () => {
    const onSelectWorkflow = vi.fn()

    it('renders vertical tabs', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        const tabs = screen.getAllByRole('tab')
        expect(tabs).toHaveLength(3)
        expect(tabs[0]).toHaveTextContent('Healthcare')
        expect(tabs[1]).toHaveTextContent('Student')
        expect(tabs[2]).toHaveTextContent('Research')
    })

    it('clicking tab filters workflows to that vertical', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        // Initially healthcare is active — 2 cards
        expect(screen.getByText('Assign ICD-10 codes')).toBeInTheDocument()

        // Click student tab
        fireEvent.click(screen.getByText('Student'))
        expect(screen.getByText('Generate study flashcards')).toBeInTheDocument()
        expect(screen.queryByText('Assign ICD-10 codes')).not.toBeInTheDocument()
    })

    it('renders workflow cards with name and description', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        expect(screen.getByText('diagnosis coder')).toBeInTheDocument()
        expect(screen.getByText('Assign ICD-10 codes')).toBeInTheDocument()
        expect(screen.getByText('patient summary')).toBeInTheDocument()
        expect(screen.getByText('Summarize patient records')).toBeInTheDocument()
    })

    it('locked vertical shows tier gate', () => {
        render(
            <WorkflowSelector
                verticals={MOCK_VERTICALS}
                onSelectWorkflow={onSelectWorkflow}
                userTier="free"
                allowedVerticals={['student']}
            />
        )
        // Healthcare is active by default but locked
        expect(screen.getByText(/Upgrade to Pro/)).toBeInTheDocument()
    })

    it('clicking card calls onSelectWorkflow', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        fireEvent.click(screen.getByText('diagnosis coder'))
        expect(onSelectWorkflow).toHaveBeenCalledWith(
            { name: 'diagnosis_coder', description: 'Assign ICD-10 codes' },
            'healthcare'
        )
    })

    it('renders correct number of cards per vertical', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        // Healthcare: 2 cards
        const healthcareCards = screen.getAllByRole('button').filter(
            btn => btn.closest('.grid') !== null
        )
        // 2 workflow card buttons in the grid
        expect(healthcareCards).toHaveLength(2)
    })

    it('highlights active vertical tab', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        const healthcareTab = screen.getByRole('tab', { name: 'Healthcare' })
        expect(healthcareTab).toHaveAttribute('aria-selected', 'true')

        const studentTab = screen.getByRole('tab', { name: 'Student' })
        expect(studentTab).toHaveAttribute('aria-selected', 'false')
    })

    it('handles empty workflow list', () => {
        render(
            <WorkflowSelector verticals={MOCK_VERTICALS} onSelectWorkflow={onSelectWorkflow} />
        )
        // Switch to research (empty)
        fireEvent.click(screen.getByText('Research'))
        expect(screen.getByText('No workflows available for this vertical.')).toBeInTheDocument()
    })
})
