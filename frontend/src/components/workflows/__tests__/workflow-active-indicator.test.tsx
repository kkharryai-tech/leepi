import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { WorkflowActiveIndicator, inferTierFromQuotaLimit } from '../workflow-active-indicator'

describe('WorkflowActiveIndicator', () => {
    it('shows "No active workflows" when idle on free tier', () => {
        render(<WorkflowActiveIndicator isExecuting={false} quotaLimit={3} />)
        expect(screen.getByText('No active workflows')).toBeInTheDocument()
    })

    it('shows "1 workflow running" when executing on free tier', () => {
        render(<WorkflowActiveIndicator isExecuting={true} quotaLimit={3} />)
        expect(screen.getByText('1 workflow running')).toBeInTheDocument()
    })

    it('shows "0 of 5 slots in use" when idle on pro tier', () => {
        render(<WorkflowActiveIndicator isExecuting={false} quotaLimit={500} />)
        expect(screen.getByText('0 of 5 slots in use')).toBeInTheDocument()
    })

    it('shows "1 of 5 slots in use" when executing on pro tier', () => {
        render(<WorkflowActiveIndicator isExecuting={true} quotaLimit={500} />)
        expect(screen.getByText('1 of 5 slots in use')).toBeInTheDocument()
    })

    it('shows "0 of 10 slots in use" for business tier', () => {
        render(<WorkflowActiveIndicator isExecuting={false} quotaLimit={-1} />)
        expect(screen.getByText('0 of 10 slots in use')).toBeInTheDocument()
    })

    it('shows "0 of 2 slots in use" for starter tier', () => {
        render(<WorkflowActiveIndicator isExecuting={false} quotaLimit={50} />)
        expect(screen.getByText('0 of 2 slots in use')).toBeInTheDocument()
    })

    it('has role="status" for accessibility', () => {
        render(<WorkflowActiveIndicator isExecuting={false} quotaLimit={3} />)
        expect(screen.getByRole('status')).toBeInTheDocument()
    })
})

describe('inferTierFromQuotaLimit', () => {
    it('returns "free" for quota limit 3', () => {
        expect(inferTierFromQuotaLimit(3)).toBe('free')
    })

    it('returns "starter" for quota limit 50', () => {
        expect(inferTierFromQuotaLimit(50)).toBe('starter')
    })

    it('returns "pro" for quota limit 500', () => {
        expect(inferTierFromQuotaLimit(500)).toBe('pro')
    })

    it('returns "business" for unlimited (-1)', () => {
        expect(inferTierFromQuotaLimit(-1)).toBe('business')
    })

    it('returns "free" for unknown limit', () => {
        expect(inferTierFromQuotaLimit(0)).toBe('free')
    })
})
