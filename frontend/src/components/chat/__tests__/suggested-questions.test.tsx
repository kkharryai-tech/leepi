import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { SuggestedQuestions } from '../suggested-questions'

describe('SuggestedQuestions', () => {
    const questions = [
        'What is the revenue breakdown by quarter?',
        'Summarize the executive summary',
        'What are the key risks mentioned?',
    ]

    it('renders nothing when questions array is empty', () => {
        const { container } = render(
            <SuggestedQuestions questions={[]} onSelect={vi.fn()} />
        )
        expect(container.firstChild).toBeNull()
    })

    it('renders all questions (up to 3)', () => {
        render(<SuggestedQuestions questions={questions} onSelect={vi.fn()} />)
        expect(screen.getByText(questions[0])).toBeInTheDocument()
        expect(screen.getByText(questions[1])).toBeInTheDocument()
        expect(screen.getByText(questions[2])).toBeInTheDocument()
    })

    it('limits to 3 questions when more provided', () => {
        const manyQuestions = [...questions, 'Fourth question', 'Fifth question']
        render(<SuggestedQuestions questions={manyQuestions} onSelect={vi.fn()} />)
        expect(screen.queryByText('Fourth question')).not.toBeInTheDocument()
    })

    it('calls onSelect with the question text when clicked', () => {
        const onSelect = vi.fn()
        render(<SuggestedQuestions questions={questions} onSelect={onSelect} />)
        fireEvent.click(screen.getByText(questions[1]))
        expect(onSelect).toHaveBeenCalledWith(questions[1])
    })

    it('renders "Try asking" label', () => {
        render(<SuggestedQuestions questions={questions} onSelect={vi.fn()} />)
        expect(screen.getByText('Try asking')).toBeInTheDocument()
    })
})
