/**
 * CRUD integration tests for interactive section components.
 *
 * Tests that checklist toggle, table add/edit/delete correctly
 * call onUpdate with the right data shape.
 */

import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { ChecklistSection } from '../checklist-section'
import { DataTableSection } from '../data-table-section'
import type { OutputSection } from '@/lib/workflow-api'

// Suppress recharts ResizeObserver warning in test env
vi.mock('recharts', async () => {
    const actual = await vi.importActual('recharts')
    return {
        ...actual,
        ResponsiveContainer: ({ children }: any) => <div>{children}</div>,
    }
})

describe('Checklist CRUD', () => {
    const checklistSection: OutputSection = {
        id: 'cl-1',
        type: 'checklist',
        title: 'Launch Tasks',
        order: 0,
        data: {
            pass_rate: 0.5,
            total: 2,
            passed: 1,
            items: [
                { requirement: 'Deploy to prod', passed: true, category: 'Infra' },
                { requirement: 'Run E2E tests', passed: false, category: 'QA' },
            ],
        },
    }

    it('calls onUpdate with toggled item when clicked', () => {
        const onUpdate = vi.fn()
        render(<ChecklistSection section={checklistSection} onUpdate={onUpdate} />)

        // Click the second item (currently false → should become true)
        fireEvent.click(screen.getByText('Run E2E tests'))

        expect(onUpdate).toHaveBeenCalledTimes(1)
        const [sectionId, newData] = onUpdate.mock.calls[0]
        expect(sectionId).toBe('cl-1')
        expect(newData.items[1].passed).toBe(true)
        expect(newData.passed).toBe(2)  // Both now passed
    })

    it('does NOT call onUpdate when onUpdate is undefined (read-only mode)', () => {
        render(<ChecklistSection section={checklistSection} />)
        fireEvent.click(screen.getByText('Run E2E tests'))
        // No crash, no error — just does nothing
    })

    it('debounces rapid clicks (300ms)', async () => {
        const onUpdate = vi.fn()
        render(<ChecklistSection section={checklistSection} onUpdate={onUpdate} />)

        const item = screen.getByText('Run E2E tests')
        fireEvent.click(item)
        fireEvent.click(item) // rapid second click — should be blocked
        fireEvent.click(item) // rapid third click — should be blocked

        expect(onUpdate).toHaveBeenCalledTimes(1) // Only first click fires
    })
})

describe('DataTable CRUD', () => {
    const tableSection: OutputSection = {
        id: 'tbl-1',
        type: 'table',
        title: 'Bug Tracker',
        order: 0,
        data: {
            headers: ['ID', 'Title', 'Status'],
            rows: [
                ['BUG-001', 'Login fails', 'Open'],
                ['BUG-002', 'Upload timeout', 'In Progress'],
            ],
        },
    }

    it('calls onUpdate with new row when Add Row clicked', () => {
        const onUpdate = vi.fn()
        render(<DataTableSection section={tableSection} onUpdate={onUpdate} />)

        fireEvent.click(screen.getByText('Add Row'))

        expect(onUpdate).toHaveBeenCalledTimes(1)
        const [sectionId, newData] = onUpdate.mock.calls[0]
        expect(sectionId).toBe('tbl-1')
        expect(newData.rows).toHaveLength(3) // 2 original + 1 new
        expect(newData.rows[2]).toEqual(['', '', '']) // Empty new row
    })

    it('calls onUpdate with row removed when delete clicked', () => {
        const onUpdate = vi.fn()
        // Mock window.confirm
        vi.spyOn(window, 'confirm').mockReturnValue(true)

        render(<DataTableSection section={tableSection} onUpdate={onUpdate} />)

        // Click the first delete button (trash icon)
        const deleteButtons = screen.getAllByTitle('Delete row')
        fireEvent.click(deleteButtons[0])

        expect(onUpdate).toHaveBeenCalledTimes(1)
        const [sectionId, newData] = onUpdate.mock.calls[0]
        expect(newData.rows).toHaveLength(1) // 2 - 1 = 1
        expect(newData.rows[0][0]).toBe('BUG-002') // First row deleted, second remains

        vi.restoreAllMocks()
    })

    it('does NOT delete when confirm is cancelled', () => {
        const onUpdate = vi.fn()
        vi.spyOn(window, 'confirm').mockReturnValue(false)

        render(<DataTableSection section={tableSection} onUpdate={onUpdate} />)

        const deleteButtons = screen.getAllByTitle('Delete row')
        fireEvent.click(deleteButtons[0])

        expect(onUpdate).not.toHaveBeenCalled()

        vi.restoreAllMocks()
    })

    it('does not render Add Row or delete buttons in read-only mode', () => {
        render(<DataTableSection section={tableSection} />)

        expect(screen.queryByText('Add Row')).not.toBeInTheDocument()
        expect(screen.queryByTitle('Delete row')).not.toBeInTheDocument()
    })

    it('rejects rows beyond MAX_ROWS limit', () => {
        const bigTable: OutputSection = {
            ...tableSection,
            data: {
                headers: ['A'],
                rows: Array.from({ length: 500 }, (_, i) => [`Row ${i}`]),
            },
        }
        const onUpdate = vi.fn()
        render(<DataTableSection section={bigTable} onUpdate={onUpdate} />)

        fireEvent.click(screen.getByText('Add Row'))

        // Should NOT call onUpdate (at 500 row limit)
        expect(onUpdate).not.toHaveBeenCalled()
    })
})

describe('SmartCardRenderer optimistic updates', () => {
    it('re-renders section after onUpdate called', async () => {
        // Import SmartCardRenderer
        const { SmartCardRenderer } = await import('../../smart-card-renderer')

        const sections: OutputSection[] = [
            {
                id: 'text-1',
                type: 'checklist',
                title: 'Tasks',
                order: 0,
                data: {
                    pass_rate: 0,
                    total: 1,
                    passed: 0,
                    items: [{ requirement: 'Write tests', passed: false }],
                },
            },
        ]

        const onSectionUpdate = vi.fn()
        render(
            <SmartCardRenderer
                sections={sections}
                onSectionUpdate={onSectionUpdate}
            />
        )

        // Click the checklist item
        await waitFor(() => {
            expect(screen.getByText('Write tests')).toBeInTheDocument()
        })
        fireEvent.click(screen.getByText('Write tests'))

        // onSectionUpdate should fire with toggled data
        expect(onSectionUpdate).toHaveBeenCalledTimes(1)
        expect(onSectionUpdate.mock.calls[0][0]).toBe('text-1')
        expect(onSectionUpdate.mock.calls[0][1].items[0].passed).toBe(true)
    })
})
