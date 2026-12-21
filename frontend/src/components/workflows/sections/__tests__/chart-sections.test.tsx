/**
 * Tests for chart section components (chart_bar, chart_pie, chart_line).
 *
 * Mocks recharts components as div passthroughs (same pattern as
 * analytics-dashboard.test.tsx) since recharts requires a real DOM
 * with SVG support that jsdom doesn't provide.
 */

import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { BarChartSection } from '../bar-chart-section'
import { PieChartSection } from '../pie-chart-section'
import { LineChartSection } from '../line-chart-section'
import type { OutputSection } from '@/lib/workflow-api'

// Mock recharts — replace with div passthroughs for testability
vi.mock('recharts', () => ({
    ResponsiveContainer: ({ children }: any) => <div data-testid="responsive-container">{children}</div>,
    BarChart: ({ children }: any) => <div data-testid="bar-chart">{children}</div>,
    PieChart: ({ children }: any) => <div data-testid="pie-chart">{children}</div>,
    LineChart: ({ children }: any) => <div data-testid="line-chart">{children}</div>,
    Bar: () => <div data-testid="bar" />,
    Pie: ({ children }: any) => <div data-testid="pie">{children}</div>,
    Line: ({ 'data-testid': testId, ...props }: any) => <div data-testid={testId || 'line'} />,
    Cell: () => <div data-testid="cell" />,
    XAxis: () => null,
    YAxis: () => null,
    CartesianGrid: () => null,
    Tooltip: () => null,
    Legend: () => <div data-testid="legend" />,
}))

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function makeSection(
    type: OutputSection['type'],
    title: string,
    data: Record<string, any>,
): OutputSection {
    return { id: `test-${type}`, type, title, order: 1, data }
}

// ---------------------------------------------------------------------------
// BarChartSection
// ---------------------------------------------------------------------------

describe('BarChartSection', () => {
    it('renders bar chart with valid data', () => {
        const section = makeSection('chart_bar', 'Revenue by Quarter', {
            series: [{ name: 'Q1', value: 120 }, { name: 'Q2', value: 180 }],
        })
        render(<BarChartSection section={section} />)
        expect(screen.getByText('Revenue by Quarter')).toBeInTheDocument()
        expect(screen.getByTestId('bar-chart')).toBeInTheDocument()
    })

    it('shows empty state when series is empty', () => {
        const section = makeSection('chart_bar', 'Empty Bar', { series: [] })
        render(<BarChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('shows empty state when series is missing', () => {
        const section = makeSection('chart_bar', 'Missing Series', {})
        render(<BarChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('filters out non-finite values', () => {
        const section = makeSection('chart_bar', 'Filtered', {
            series: [
                { name: 'Good', value: 100 },
                { name: 'Bad', value: NaN },
                { name: 'Null', value: null },
            ],
        })
        render(<BarChartSection section={section} />)
        // Should still render chart (1 valid item)
        expect(screen.getByTestId('bar-chart')).toBeInTheDocument()
    })

    it('renders title correctly', () => {
        const section = makeSection('chart_bar', 'Custom Title', {
            series: [{ name: 'A', value: 10 }],
        })
        render(<BarChartSection section={section} />)
        expect(screen.getByText('Custom Title')).toBeInTheDocument()
    })
})

// ---------------------------------------------------------------------------
// PieChartSection
// ---------------------------------------------------------------------------

describe('PieChartSection', () => {
    it('renders pie chart with valid data', () => {
        const section = makeSection('chart_pie', 'Market Share', {
            slices: [{ name: 'A', value: 60 }, { name: 'B', value: 40 }],
        })
        render(<PieChartSection section={section} />)
        expect(screen.getByText('Market Share')).toBeInTheDocument()
        expect(screen.getByTestId('pie-chart')).toBeInTheDocument()
    })

    it('shows empty state when slices is empty', () => {
        const section = makeSection('chart_pie', 'Empty Pie', { slices: [] })
        render(<PieChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('shows empty state when slices is missing', () => {
        const section = makeSection('chart_pie', 'Missing Slices', {})
        render(<PieChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('filters out non-finite values', () => {
        const section = makeSection('chart_pie', 'Filtered', {
            slices: [
                { name: 'Good', value: 50 },
                { name: 'Bad', value: Infinity },
            ],
        })
        render(<PieChartSection section={section} />)
        expect(screen.getByTestId('pie-chart')).toBeInTheDocument()
    })

    it('renders legend when show_legend is true', () => {
        const section = makeSection('chart_pie', 'With Legend', {
            slices: [{ name: 'A', value: 100 }],
            show_legend: true,
        })
        render(<PieChartSection section={section} />)
        expect(screen.getByTestId('legend')).toBeInTheDocument()
    })

    it('renders legend by default', () => {
        const section = makeSection('chart_pie', 'Default Legend', {
            slices: [{ name: 'A', value: 100 }],
        })
        render(<PieChartSection section={section} />)
        expect(screen.getByTestId('legend')).toBeInTheDocument()
    })
})

// ---------------------------------------------------------------------------
// LineChartSection
// ---------------------------------------------------------------------------

describe('LineChartSection', () => {
    it('renders line chart with valid data', () => {
        const section = makeSection('chart_line', 'Monthly Trend', {
            series: [{ x: 'Jan', y: 100 }, { x: 'Feb', y: 150 }],
        })
        render(<LineChartSection section={section} />)
        expect(screen.getByText('Monthly Trend')).toBeInTheDocument()
        expect(screen.getByTestId('line-chart')).toBeInTheDocument()
    })

    it('shows empty state when series is empty', () => {
        const section = makeSection('chart_line', 'Empty Line', { series: [] })
        render(<LineChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('shows empty state when series is missing', () => {
        const section = makeSection('chart_line', 'Missing Series', {})
        render(<LineChartSection section={section} />)
        expect(screen.getByText('No chart data available')).toBeInTheDocument()
    })

    it('filters entries without valid x value', () => {
        const section = makeSection('chart_line', 'Filtered', {
            series: [
                { x: 'Jan', y: 100 },
                { x: '', y: 200 },
                { y: 300 },
            ],
        })
        render(<LineChartSection section={section} />)
        // Should still render (1 valid item)
        expect(screen.getByTestId('line-chart')).toBeInTheDocument()
    })

    it('renders title correctly', () => {
        const section = makeSection('chart_line', 'Revenue Trend', {
            series: [{ x: 'Jan', y: 100 }],
        })
        render(<LineChartSection section={section} />)
        expect(screen.getByText('Revenue Trend')).toBeInTheDocument()
    })

    it('renders legend for multi-line charts', () => {
        const section = makeSection('chart_line', 'Multi Line', {
            series: [{ x: 'Jan', y: 100, projected: 90 }],
            lines: [
                { dataKey: 'y', name: 'Actual', color: '#10B981' },
                { dataKey: 'projected', name: 'Projected', color: '#3B82F6' },
            ],
        })
        render(<LineChartSection section={section} />)
        expect(screen.getByTestId('legend')).toBeInTheDocument()
    })
})
