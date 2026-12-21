/**
 * Tests for WorkflowSidebar — saved workflows list panel.
 */
import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { WorkflowSidebar } from '../workflow-sidebar'
import type { CustomWorkflow } from '@/lib/workflow-api'

function makeWorkflow(overrides: Partial<CustomWorkflow> = {}): CustomWorkflow {
    return {
        id: 'wf-1',
        name: 'test_workflow',
        description: 'A test workflow',
        vertical: 'healthcare',
        definition: { name: 'test_workflow', steps: [] },
        is_published: false,
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
        ...overrides,
    }
}

const defaultProps = {
    workflows: [] as CustomWorkflow[],
    isLoading: false,
    onSelectWorkflow: vi.fn(),
    onDeleteWorkflow: vi.fn(),
}

describe('WorkflowSidebar', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders header with title', () => {
        render(<WorkflowSidebar {...defaultProps} />)
        expect(screen.getByText('My Creations')).toBeInTheDocument()
    })

    it('shows loading spinner when isLoading is true', () => {
        render(<WorkflowSidebar {...defaultProps} isLoading />)
        // Loader2 with animate-spin class
        const spinner = document.querySelector('.animate-spin')
        expect(spinner).not.toBeNull()
    })

    it('shows empty state when no workflows', () => {
        render(<WorkflowSidebar {...defaultProps} />)
        expect(screen.getByTestId('sidebar-empty-state')).toBeInTheDocument()
        expect(screen.getByText('Nothing saved yet')).toBeInTheDocument()
    })

    it('renders workflow items with Title Case names', () => {
        const workflows = [
            makeWorkflow({ id: 'wf-1', name: 'patient_summary' }),
            makeWorkflow({ id: 'wf-2', name: 'budget_planner' }),
        ]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        expect(screen.getByText('Patient Summary')).toBeInTheDocument()
        expect(screen.getByText('Budget Planner')).toBeInTheDocument()
    })

    it('calls onSelectWorkflow when clicking a workflow item', () => {
        const workflows = [makeWorkflow({ id: 'wf-abc' })]
        const onSelect = vi.fn()
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} onSelectWorkflow={onSelect} />)
        fireEvent.click(screen.getByText('Test Workflow'))
        expect(onSelect).toHaveBeenCalledWith('wf-abc')
    })

    it('shows delete button on hover and calls onDeleteWorkflow', () => {
        const workflows = [makeWorkflow({ id: 'wf-del' })]
        const onDelete = vi.fn()
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} onDeleteWorkflow={onDelete} />)
        // Simulate hover to reveal delete button
        const item = screen.getByTestId('sidebar-workflow-item')
        fireEvent.mouseEnter(item)
        const deleteBtn = screen.getByTestId('sidebar-delete-btn')
        fireEvent.click(deleteBtn)
        expect(onDelete).toHaveBeenCalledWith('wf-del')
    })

    it('shows workflow count in header', () => {
        const workflows = [
            makeWorkflow({ id: 'wf-1' }),
            makeWorkflow({ id: 'wf-2' }),
            makeWorkflow({ id: 'wf-3' }),
        ]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        expect(screen.getByText('3')).toBeInTheDocument()
    })

    it('shows vertical text on items', () => {
        const workflows = [makeWorkflow({ id: 'wf-1', vertical: 'healthcare' })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        expect(screen.getByText('healthcare')).toBeInTheDocument()
    })

    it('shows step count from definition on items', () => {
        const workflows = [makeWorkflow({
            id: 'wf-1',
            definition: { name: 'test', steps: [{ type: 'retriever' }, { type: 'generator' }] },
        })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        expect(screen.getByText(/2 steps/)).toBeInTheDocument()
    })

    it('accepts className prop', () => {
        render(<WorkflowSidebar {...defaultProps} className="custom-class" />)
        expect(screen.getByTestId('workflow-sidebar')).toHaveClass('custom-class')
    })

    // ── hasMore / onLoadMore (server-side pagination) ──

    it('shows "Load more" button when hasMore is true', () => {
        const workflows = [makeWorkflow({ id: 'wf-1' })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} hasMore onLoadMore={vi.fn()} />)
        expect(screen.getByTestId('sidebar-load-more')).toBeInTheDocument()
    })

    it('hides "Load more" button when hasMore is false', () => {
        const workflows = [makeWorkflow({ id: 'wf-1' })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} hasMore={false} />)
        expect(screen.queryByTestId('sidebar-load-more')).not.toBeInTheDocument()
    })

    it('hides "Load more" button when hasMore is not provided', () => {
        const workflows = [makeWorkflow({ id: 'wf-1' })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        expect(screen.queryByTestId('sidebar-load-more')).not.toBeInTheDocument()
    })

    it('calls onLoadMore when "Load more" is clicked', () => {
        const onLoadMore = vi.fn()
        const workflows = [makeWorkflow({ id: 'wf-1' })]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} hasMore onLoadMore={onLoadMore} />)
        fireEvent.click(screen.getByTestId('sidebar-load-more'))
        expect(onLoadMore).toHaveBeenCalledOnce()
    })

    it('reads stepCount from slim workflow when definition is absent', () => {
        // Slim response has stepCount but no definition
        const wf = makeWorkflow({ id: 'wf-1' }) as any
        wf.stepCount = 4
        delete wf.definition
        render(<WorkflowSidebar {...defaultProps} workflows={[wf]} />)
        expect(screen.getByText(/4 steps/)).toBeInTheDocument()
    })

    it('renders all passed workflows (no client-side slicing)', () => {
        const workflows = Array.from({ length: 15 }, (_, i) =>
            makeWorkflow({ id: `wf-${i}`, name: `workflow_${i}` }),
        )
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} />)
        // All 15 should be rendered (server handles pagination now)
        const items = screen.getAllByTestId('sidebar-workflow-item')
        expect(items.length).toBe(15)
    })

    it('shows total count in header when totalCount prop is provided', () => {
        const workflows = [
            makeWorkflow({ id: 'wf-1' }),
            makeWorkflow({ id: 'wf-2' }),
        ]
        render(<WorkflowSidebar {...defaultProps} workflows={workflows} totalCount={10} />)
        // Should show total (10) not loaded count (2)
        expect(screen.getByText('10')).toBeInTheDocument()
    })
})
