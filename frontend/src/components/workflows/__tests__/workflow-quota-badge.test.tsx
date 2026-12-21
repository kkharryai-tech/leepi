import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { WorkflowQuotaBadge } from '../workflow-quota-badge'

describe('WorkflowQuotaBadge', () => {
    it('renders remaining count', () => {
        render(<WorkflowQuotaBadge remaining={7} limit={10} />)
        expect(screen.getByText('7/10 remaining')).toBeInTheDocument()
    })

    it('renders warning when low (<=10%)', () => {
        render(<WorkflowQuotaBadge remaining={1} limit={10} />)
        const badge = screen.getByRole('status')
        expect(badge).toHaveTextContent('1/10 remaining')
        // Low state uses yellow styling
        expect(badge.className).toContain('yellow')
    })

    it('renders exhausted state', () => {
        render(<WorkflowQuotaBadge remaining={0} limit={10} />)
        expect(screen.getByRole('status')).toHaveTextContent('Quota exhausted')
    })

    it('renders unlimited for business tier', () => {
        render(<WorkflowQuotaBadge remaining={-1} limit={-1} />)
        expect(screen.getByText('Unlimited')).toBeInTheDocument()
    })
})
