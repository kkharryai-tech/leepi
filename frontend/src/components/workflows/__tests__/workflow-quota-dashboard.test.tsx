import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { WorkflowQuotaDashboard } from '../workflow-quota-dashboard'

describe('WorkflowQuotaDashboard', () => {
    it('renders usage count and remaining text', () => {
        render(
            <WorkflowQuotaDashboard remaining={7} limit={10} used={3} month="2026-02" />
        )
        expect(screen.getByText('3/10')).toBeInTheDocument()
        expect(screen.getByText('7 reports remaining')).toBeInTheDocument()
    })

    it('shows singular "report" when remaining is 1', () => {
        render(
            <WorkflowQuotaDashboard remaining={1} limit={10} used={9} month="2026-02" />
        )
        expect(screen.getByText('1 report remaining')).toBeInTheDocument()
    })

    it('renders "Unlimited workflows" for business tier', () => {
        render(
            <WorkflowQuotaDashboard remaining={-1} limit={-1} used={0} month="2026-02" />
        )
        expect(screen.getByText('Unlimited workflows')).toBeInTheDocument()
    })

    it('shows "No reports remaining" when exhausted', () => {
        render(
            <WorkflowQuotaDashboard remaining={0} limit={3} used={3} month="2026-02" />
        )
        expect(screen.getByText('No reports remaining this month')).toBeInTheDocument()
    })

    it('shows upgrade CTA when exhausted', () => {
        render(
            <WorkflowQuotaDashboard remaining={0} limit={3} used={3} month="2026-02" />
        )
        const link = screen.getByRole('link')
        expect(link).toHaveAttribute('href', '/settings')
    })

    it('does not show upgrade CTA when remaining > 0', () => {
        render(
            <WorkflowQuotaDashboard remaining={5} limit={10} used={5} month="2026-02" />
        )
        expect(screen.queryByRole('link')).not.toBeInTheDocument()
    })

    it('renders progress bar with correct aria attributes', () => {
        render(
            <WorkflowQuotaDashboard remaining={7} limit={10} used={3} month="2026-02" />
        )
        const bar = screen.getByRole('progressbar')
        expect(bar).toHaveAttribute('aria-valuenow', '3')
        expect(bar).toHaveAttribute('aria-valuemax', '10')
    })

    it('renders formatted month label', () => {
        render(
            <WorkflowQuotaDashboard remaining={7} limit={10} used={3} month="2026-02" />
        )
        expect(screen.getByText('February 2026')).toBeInTheDocument()
    })

    it('renders yellow bar when low (<=10%)', () => {
        render(
            <WorkflowQuotaDashboard remaining={1} limit={10} used={9} month="2026-02" />
        )
        const bar = screen.getByRole('progressbar')
        expect(bar.className).toContain('yellow')
    })

    it('renders red bar when exhausted', () => {
        render(
            <WorkflowQuotaDashboard remaining={0} limit={3} used={3} month="2026-02" />
        )
        const bar = screen.getByRole('progressbar')
        expect(bar.className).toContain('red')
    })

    it('renders primary-colored bar for normal usage', () => {
        // FIX: The progress bar was refactored from a hardcoded 'bg-blue-500'
        // class to the design system token 'bg-primary' for normal usage state.
        // The test now checks for 'bg-primary' which is the actual class applied
        // by the component when usage is in the normal range (not low/exhausted).
        render(
            <WorkflowQuotaDashboard remaining={7} limit={10} used={3} month="2026-02" />
        )
        const bar = screen.getByRole('progressbar')
        expect(bar.className).toContain('bg-primary')
    })
})
