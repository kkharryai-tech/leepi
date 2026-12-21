import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { WorkflowTierGate } from '../workflow-tier-gate'

describe('WorkflowTierGate', () => {
    it('renders vertical label', () => {
        render(<WorkflowTierGate vertical="healthcare" userTier="free" />)
        expect(screen.getByText(/Upgrade to Pro to unlock Healthcare workflows/)).toBeInTheDocument()
    })

    it('renders upgrade link pointing to /settings', () => {
        render(<WorkflowTierGate vertical="research" userTier="free" />)
        const link = screen.getByRole('link', { name: 'Upgrade Plan' })
        expect(link).toHaveAttribute('href', '/settings')
    })

    it('renders correct label for real_estate vertical', () => {
        render(<WorkflowTierGate vertical="real_estate" userTier="starter" />)
        expect(screen.getByText(/Real Estate/)).toBeInTheDocument()
    })

    it('renders correct label for student vertical', () => {
        render(<WorkflowTierGate vertical="student" userTier="free" />)
        expect(screen.getByText(/Student/)).toBeInTheDocument()
    })

    it('falls back to raw vertical string for unknown verticals', () => {
        render(<WorkflowTierGate vertical="finance" userTier="free" />)
        expect(screen.getByText(/finance/)).toBeInTheDocument()
    })
})
