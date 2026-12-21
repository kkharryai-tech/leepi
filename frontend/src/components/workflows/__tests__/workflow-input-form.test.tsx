import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { WorkflowInputForm } from '../workflow-input-form'

const MOCK_DOCUMENTS = [
    { id: 'doc-1', title: 'Annual Report 2025' },
    { id: 'doc-2', title: 'Q4 Financials' },
]

describe('WorkflowInputForm', () => {
    const onSubmit = vi.fn()

    it('renders document selector with documents', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} />)
        expect(screen.getByText('Annual Report 2025')).toBeInTheDocument()
        expect(screen.getByText('Q4 Financials')).toBeInTheDocument()
    })

    it('shows empty state when no documents', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={[]} />)
        expect(screen.getByText(/No documents available/)).toBeInTheDocument()
    })

    it('submit with documents passes document ids', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} />)

        // Select first document
        const checkbox = screen.getAllByRole('checkbox')[0]
        fireEvent.click(checkbox)

        // Type query
        const queryInput = screen.getByLabelText('Query input')
        fireEvent.change(queryInput, { target: { value: 'Analyze revenue trends' } })

        // Submit
        fireEvent.click(screen.getByText('Execute Workflow'))

        expect(onSubmit).toHaveBeenCalledWith('Analyze revenue trends', ['doc-1'])
    })

    it('select all / clear all toggles', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} />)

        // Click select all
        fireEvent.click(screen.getByText('Select all'))
        const checkboxes = screen.getAllByRole('checkbox')
        checkboxes.forEach(cb => expect(cb).toBeChecked())

        // Click clear
        fireEvent.click(screen.getByText('Clear'))
        checkboxes.forEach(cb => expect(cb).not.toBeChecked())
    })

    it('submit without documents passes empty array', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} />)

        const queryInput = screen.getByLabelText('Query input')
        fireEvent.change(queryInput, { target: { value: 'General analysis' } })
        fireEvent.click(screen.getByText('Execute Workflow'))

        expect(onSubmit).toHaveBeenCalledWith('General analysis', [])
    })

    it('disables submit when disabled prop is true', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} disabled={true} documents={MOCK_DOCUMENTS} />)
        expect(screen.getByText('Execute Workflow')).toBeDisabled()
    })

    it('disables submit when query is empty', () => {
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} />)
        expect(screen.getByText('Execute Workflow')).toBeDisabled()
    })

    it('renders URL input section', () => {
        const onIngestUrl = vi.fn()
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} onIngestUrl={onIngestUrl} />)
        expect(screen.getByPlaceholderText(/https:\/\//)).toBeInTheDocument()
        expect(screen.getByText('Add URL')).toBeInTheDocument()
    })

    it('calls onIngestUrl when URL is submitted', () => {
        const onIngestUrl = vi.fn()
        render(<WorkflowInputForm onSubmit={onSubmit} documents={MOCK_DOCUMENTS} onIngestUrl={onIngestUrl} />)

        const urlInput = screen.getByPlaceholderText(/https:\/\//)
        fireEvent.change(urlInput, { target: { value: 'https://example.com/article' } })
        fireEvent.click(screen.getByText('Add URL'))

        expect(onIngestUrl).toHaveBeenCalledWith('https://example.com/article')
    })
})
