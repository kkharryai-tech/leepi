/**
 * Tests for Phase 4 visual polish on 6 existing section components:
 * - MetricSection: ring gauge for percentages
 * - DataTableSection: zebra, hover, sticky header
 * - KeyValueSection: hover + hierarchy
 * - ChecklistSection: ring gauge
 * - TimelineSection: colored status dots
 * - HeaderSection: gradient banner
 */

import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MetricSection } from '../metric-section'
import { DataTableSection } from '../data-table-section'
import { KeyValueSection } from '../key-value-section'
import { ChecklistSection } from '../checklist-section'
import { TimelineSection } from '../timeline-section'
import { HeaderSection } from '../header-section'
import type { OutputSection } from '@/lib/workflow-api'

// Mock react-markdown to avoid ESM issues
vi.mock('react-markdown', () => ({
    default: ({ children }: any) => <div>{children}</div>,
}))
vi.mock('remark-gfm', () => ({ default: () => {} }))

// Mock recharts for ring gauges in metric/checklist
vi.mock('recharts', () => ({
    ResponsiveContainer: ({ children }: any) => <div data-testid="responsive-container">{children}</div>,
    PieChart: ({ children }: any) => <div data-testid="pie-chart">{children}</div>,
    Pie: ({ children }: any) => <div data-testid="pie">{children}</div>,
    Cell: () => <div data-testid="cell" />,
}))

function makeSection(
    type: OutputSection['type'],
    title: string,
    data: Record<string, any>,
): OutputSection {
    return { id: `test-${type}`, type, title, order: 1, data }
}

// ---------------------------------------------------------------------------
// MetricSection — ring gauge for percentages
// ---------------------------------------------------------------------------

describe('MetricSection polish', () => {
    it('renders ring gauge when value is a percentage string', () => {
        const section = makeSection('metric', 'Compliance', {
            value: '92%', label: 'Pass Rate', unit: '%',
        })
        render(<MetricSection section={section} />)
        expect(screen.getByTestId('pie-chart')).toBeInTheDocument()
    })

    it('does NOT render ring gauge for non-percentage values', () => {
        const section = makeSection('metric', 'Count', {
            value: '42', label: 'Documents',
        })
        render(<MetricSection section={section} />)
        expect(screen.queryByTestId('pie-chart')).not.toBeInTheDocument()
    })

    it('applies green color class for high percentage (>=80)', () => {
        const section = makeSection('metric', 'Score', {
            value: '95%', label: 'Overall',
        })
        const { container } = render(<MetricSection section={section} />)
        expect(container.querySelector('.text-green-600')).toBeInTheDocument()
    })

    it('applies yellow color class for medium percentage (50-79)', () => {
        const section = makeSection('metric', 'Score', {
            value: '65%', label: 'Partial',
        })
        const { container } = render(<MetricSection section={section} />)
        expect(container.querySelector('.text-yellow-600')).toBeInTheDocument()
    })

    it('applies red color class for low percentage (<50)', () => {
        const section = makeSection('metric', 'Score', {
            value: '25%', label: 'Low',
        })
        const { container } = render(<MetricSection section={section} />)
        expect(container.querySelector('.text-red-600')).toBeInTheDocument()
    })
})

// ---------------------------------------------------------------------------
// DataTableSection — zebra, hover, sticky header
// ---------------------------------------------------------------------------

describe('DataTableSection polish', () => {
    it('applies zebra striping class to non-highlighted rows', () => {
        const section = makeSection('table', 'Results', {
            headers: ['A', 'B'],
            rows: [['1', '2'], ['3', '4'], ['5', '6']],
        })
        const { container } = render(<DataTableSection section={section} />)
        // Odd rows should have zebra class
        const rows = container.querySelectorAll('tbody tr')
        expect(rows.length).toBe(3)
        // Check that non-highlighted rows have the zebra class
        expect(rows[1].className).toContain('odd:bg-muted/30')
    })

    it('applies hover class to rows', () => {
        const section = makeSection('table', 'Results', {
            headers: ['A'], rows: [['1']],
        })
        const { container } = render(<DataTableSection section={section} />)
        const row = container.querySelector('tbody tr')
        expect(row?.className).toContain('hover:bg-accent/50')
    })

    it('renders sticky header wrapper with max height', () => {
        const section = makeSection('table', 'Results', {
            headers: ['A'], rows: [['1']],
        })
        const { container } = render(<DataTableSection section={section} />)
        const wrapper = container.querySelector('.max-h-\\[400px\\]')
        expect(wrapper).toBeInTheDocument()
    })

    it('applies sticky class to table header', () => {
        const section = makeSection('table', 'Results', {
            headers: ['A'], rows: [['1']],
        })
        const { container } = render(<DataTableSection section={section} />)
        const thead = container.querySelector('thead tr')
        expect(thead?.className).toContain('sticky')
    })
})

// ---------------------------------------------------------------------------
// KeyValueSection — hover + hierarchy
// ---------------------------------------------------------------------------

describe('KeyValueSection polish', () => {
    it('applies hover transition class to items', () => {
        const section = makeSection('key_value', 'Info', {
            items: [{ label: 'Name', value: 'Alice' }],
        })
        const { container } = render(<KeyValueSection section={section} />)
        const item = container.querySelector('.hover\\:bg-muted\\/80')
        expect(item).toBeInTheDocument()
    })

    it('renders value with font-semibold class', () => {
        const section = makeSection('key_value', 'Info', {
            items: [{ label: 'Name', value: 'Alice' }],
        })
        render(<KeyValueSection section={section} />)
        const valueEl = screen.getByText('Alice')
        expect(valueEl.className).toContain('font-semibold')
    })

    it('renders value with text-base for hierarchy', () => {
        const section = makeSection('key_value', 'Info', {
            items: [{ label: 'Name', value: 'Alice' }],
        })
        render(<KeyValueSection section={section} />)
        const valueEl = screen.getByText('Alice')
        expect(valueEl.className).toContain('text-base')
    })
})

// ---------------------------------------------------------------------------
// ChecklistSection — ring gauge
// ---------------------------------------------------------------------------

describe('ChecklistSection polish', () => {
    it('renders ring gauge instead of flat progress bar', () => {
        const section = makeSection('checklist', 'Compliance', {
            pass_rate: 0.85, passed: 17, total: 20,
            items: [{ requirement: 'Check A', passed: true }],
        })
        render(<ChecklistSection section={section} />)
        expect(screen.getByTestId('pie-chart')).toBeInTheDocument()
    })

    it('shows pass percentage text', () => {
        const section = makeSection('checklist', 'Audit', {
            pass_rate: 0.75, passed: 15, total: 20,
            items: [{ requirement: 'Check A', passed: true }],
        })
        render(<ChecklistSection section={section} />)
        expect(screen.getByText('75%')).toBeInTheDocument()
    })

    it('applies green color for high pass rate', () => {
        const section = makeSection('checklist', 'Audit', {
            pass_rate: 0.9, passed: 9, total: 10,
            items: [{ requirement: 'Check', passed: true }],
        })
        const { container } = render(<ChecklistSection section={section} />)
        expect(container.querySelector('.text-green-600')).toBeInTheDocument()
    })
})

// ---------------------------------------------------------------------------
// TimelineSection — colored status dots
// ---------------------------------------------------------------------------

describe('TimelineSection polish', () => {
    it('renders green dot for completed status', () => {
        const section = makeSection('timeline', 'History', {
            events: [{ date: '2024-01-01', title: 'Done', status: 'complete' }],
        })
        const { container } = render(<TimelineSection section={section} />)
        const dot = container.querySelector('.bg-green-500')
        expect(dot).toBeInTheDocument()
    })

    it('renders yellow dot with pulse for in_progress status', () => {
        const section = makeSection('timeline', 'History', {
            events: [{ date: '2024-01-01', title: 'Working', status: 'in_progress' }],
        })
        const { container } = render(<TimelineSection section={section} />)
        const dot = container.querySelector('.bg-yellow-500')
        expect(dot).toBeInTheDocument()
    })

    it('renders red dot for failed status', () => {
        const section = makeSection('timeline', 'History', {
            events: [{ date: '2024-01-01', title: 'Error', status: 'failed' }],
        })
        const { container } = render(<TimelineSection section={section} />)
        const dot = container.querySelector('.bg-red-500')
        expect(dot).toBeInTheDocument()
    })

    it('renders status badge with matching color', () => {
        const section = makeSection('timeline', 'History', {
            events: [{ date: '2024-01-01', title: 'Done', status: 'complete' }],
        })
        const { container } = render(<TimelineSection section={section} />)
        const badge = container.querySelector('.bg-green-100')
        expect(badge).toBeInTheDocument()
    })

    it('renders gradient connecting line for multi-event timeline', () => {
        const section = makeSection('timeline', 'History', {
            events: [
                { date: '2024-01-01', title: 'First' },
                { date: '2024-02-01', title: 'Second' },
            ],
        })
        const { container } = render(<TimelineSection section={section} />)
        const line = container.querySelector('.bg-gradient-to-b')
        expect(line).toBeInTheDocument()
    })
})

// ---------------------------------------------------------------------------
// HeaderSection — gradient banner
// ---------------------------------------------------------------------------

describe('HeaderSection polish', () => {
    it('renders gradient background for critical severity', () => {
        const section = makeSection('header', 'Alert', {
            content: 'Critical issue', severity: 'critical',
        })
        const { container } = render(<HeaderSection section={section} />)
        const card = container.querySelector('.border-l-4')
        expect(card).toBeInTheDocument()
    })

    it('renders left border accent for high severity', () => {
        const section = makeSection('header', 'Warning', {
            content: 'High issue', severity: 'high',
        })
        const { container } = render(<HeaderSection section={section} />)
        const card = container.querySelector('.border-l-orange-400')
        expect(card).toBeInTheDocument()
    })

    it('renders no gradient when severity is absent', () => {
        const section = makeSection('header', 'Summary', {
            content: 'Normal report',
        })
        const { container } = render(<HeaderSection section={section} />)
        const gradientCard = container.querySelector('.border-l-4')
        expect(gradientCard).not.toBeInTheDocument()
    })

    it('still renders severity badge', () => {
        const section = makeSection('header', 'Alert', {
            content: 'Warning', severity: 'medium',
        })
        render(<HeaderSection section={section} />)
        expect(screen.getByText('MEDIUM')).toBeInTheDocument()
    })
})
