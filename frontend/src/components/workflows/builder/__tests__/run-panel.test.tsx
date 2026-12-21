/**
 * Tests for RunPanel — document selection, validation,
 * Run button behavior, and navigation.
 */
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// ─── Mocks ───

const mockGenerateAndRun = vi.fn()
const mockBackToLanding = vi.fn()

vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: vi.fn(() => ({
        runConfig: null,
        generateAndRun: mockGenerateAndRun,
        backToLanding: mockBackToLanding,
    })),
}))

const mockDocs = [
    { id: 'doc-1', title: 'Report A', status: 'completed' },
    { id: 'doc-2', title: 'Report B', status: 'completed' },
    { id: 'doc-3', title: 'Still Processing', status: 'processing' },
]

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn(() => ({ data: mockDocs })),
}))

import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { RunPanel } from '../run-panel'

const mockStore = vi.mocked(useWorkflowBuilderStore)

const defaultConfig = {
    prompt: 'Analyze financial documents',
    displayName: 'Financial Analysis',
    description: 'Comprehensive financial review',
}

function renderWithConfig(config = defaultConfig) {
    mockStore.mockReturnValue({
        runConfig: config,
        generateAndRun: mockGenerateAndRun,
        backToLanding: mockBackToLanding,
    } as any)
    return render(<RunPanel />)
}

describe('RunPanel', () => {
    beforeEach(() => {
        vi.resetAllMocks()
    })

    // ─── Conditional Rendering ───

    it('should return null when runConfig is null', () => {
        mockStore.mockReturnValue({
            runConfig: null,
            generateAndRun: mockGenerateAndRun,
            backToLanding: mockBackToLanding,
        } as any)

        const { container } = render(<RunPanel />)
        expect(container.innerHTML).toBe('')
    })

    it('should render workflow title without description', () => {
        renderWithConfig()

        expect(screen.getByTestId('run-panel-title')).toHaveTextContent('Financial Analysis')
        expect(screen.queryByText('Comprehensive financial review')).not.toBeInTheDocument()
    })

    // ─── Document Selection ───

    it('should NOT auto-select any documents when no documentIds in config', () => {
        renderWithConfig()

        const checkboxes = screen.getAllByRole('checkbox')
        // Only 2 completed docs should render (doc-3 is processing)
        expect(checkboxes).toHaveLength(2)
        expect(checkboxes[0]).not.toBeChecked()
        expect(checkboxes[1]).not.toBeChecked()
    })

    it('should pre-select documents when runConfig includes documentIds', () => {
        renderWithConfig({
            ...defaultConfig,
            documentIds: ['doc-1', 'doc-2'],
        })

        const checkboxes = screen.getAllByRole('checkbox')
        expect(checkboxes[0]).toBeChecked()
        expect(checkboxes[1]).toBeChecked()
    })

    it('should pre-select only matching documents from documentIds', () => {
        renderWithConfig({
            ...defaultConfig,
            documentIds: ['doc-1'],
        })

        const checkboxes = screen.getAllByRole('checkbox')
        expect(checkboxes[0]).toBeChecked()
        expect(checkboxes[1]).not.toBeChecked()
    })

    it('should toggle individual document checkbox', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        const checkboxes = screen.getAllByRole('checkbox')
        await user.click(checkboxes[0])

        expect(checkboxes[0]).toBeChecked()
        expect(checkboxes[1]).not.toBeChecked()
    })

    it('should clear all docs on Clear click', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        // First select all, then clear
        await user.click(screen.getByTestId('select-all-docs'))
        await user.click(screen.getByTestId('clear-docs'))

        const checkboxes = screen.getAllByRole('checkbox')
        expect(checkboxes[0]).not.toBeChecked()
        expect(checkboxes[1]).not.toBeChecked()
    })

    it('should select all docs on Select All click', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        await user.click(screen.getByTestId('select-all-docs'))

        const checkboxes = screen.getAllByRole('checkbox')
        expect(checkboxes[0]).toBeChecked()
        expect(checkboxes[1]).toBeChecked()
    })

    it('should show source count starting at 0', () => {
        renderWithConfig()

        expect(screen.getByText('Sources (0/2)')).toBeInTheDocument()
    })

    it('should show no-docs message when no completed documents', () => {
        vi.mocked(useDocumentsQuery).mockReturnValue({
            data: [{ id: 'doc-x', title: 'X', status: 'processing' }],
        } as any)
        renderWithConfig()

        expect(screen.getByTestId('no-docs-message')).toBeInTheDocument()
    })

    // ─── Validation ───

    it('should show validation error when clicking Run with no docs selected', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        await user.click(screen.getByTestId('run-button'))

        expect(screen.getByTestId('doc-validation-error')).toHaveTextContent(
            'Please select at least one source',
        )
        expect(mockGenerateAndRun).not.toHaveBeenCalled()
    })

    it('should clear validation error when selecting a doc', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        // Trigger validation error
        await user.click(screen.getByTestId('run-button'))
        expect(screen.getByTestId('doc-validation-error')).toBeInTheDocument()

        // Select a doc — error should clear
        const checkboxes = screen.getAllByRole('checkbox')
        await user.click(checkboxes[0])

        expect(screen.queryByTestId('doc-validation-error')).not.toBeInTheDocument()
    })

    it('should clear validation error when clicking Select All', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        // Trigger validation error
        await user.click(screen.getByTestId('run-button'))
        expect(screen.getByTestId('doc-validation-error')).toBeInTheDocument()

        // Select all — error should clear
        await user.click(screen.getByTestId('select-all-docs'))
        expect(screen.queryByTestId('doc-validation-error')).not.toBeInTheDocument()
    })

    // ─── Additional Instructions ───

    it('should update additional instructions textarea', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        const textarea = screen.getByTestId('additional-instructions')
        await user.type(textarea, 'Focus on Q4')

        expect(textarea).toHaveValue('Focus on Q4')
    })

    // ─── Run Button ───

    it('should call generateAndRun with selected docs on Run click', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        // First select docs
        const checkboxes = screen.getAllByRole('checkbox')
        await user.click(checkboxes[0])
        await user.click(checkboxes[1])

        await user.click(screen.getByTestId('run-button'))

        expect(mockGenerateAndRun).toHaveBeenCalledWith(
            'Analyze financial documents',
            ['doc-1', 'doc-2'],
        )
    })

    it('should append additional instructions to prompt', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        // Select a doc first (required for validation)
        const checkboxes = screen.getAllByRole('checkbox')
        await user.click(checkboxes[0])

        await user.type(screen.getByTestId('additional-instructions'), 'Focus on Q4 revenue')
        await user.click(screen.getByTestId('run-button'))

        expect(mockGenerateAndRun).toHaveBeenCalledWith(
            expect.stringContaining('Additional instructions: Focus on Q4 revenue'),
            ['doc-1'],
        )
    })

    // ─── Navigation ───

    it('should call backToLanding on Back button click', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        await user.click(screen.getByTestId('run-panel-back'))

        expect(mockBackToLanding).toHaveBeenCalled()
    })

    it('should call backToLanding on Cancel button click', async () => {
        const user = userEvent.setup()
        renderWithConfig()

        await user.click(screen.getByText('Cancel'))

        expect(mockBackToLanding).toHaveBeenCalled()
    })
})
