import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { ReportStatusBadge } from '../report-status-badge'

describe('ReportStatusBadge', () => {
    it('shows "Done" for completed, not shared', () => {
        render(<ReportStatusBadge status="completed" />)
        expect(screen.getByText('Done')).toBeInTheDocument()
    })

    it('shows "Shared" for completed + shared', () => {
        render(<ReportStatusBadge status="completed" isShared />)
        expect(screen.getByText('Shared')).toBeInTheDocument()
    })

    it('shows "Error" for failed', () => {
        render(<ReportStatusBadge status="failed" />)
        expect(screen.getByText('Error')).toBeInTheDocument()
    })

    it('shows "Processing" for running', () => {
        render(<ReportStatusBadge status="running" />)
        expect(screen.getByText('Processing')).toBeInTheDocument()
    })

    it('shows "Waiting" for pending', () => {
        render(<ReportStatusBadge status="pending" />)
        expect(screen.getByText('Waiting')).toBeInTheDocument()
    })

    it('shows "Cancelled" for cancelled', () => {
        render(<ReportStatusBadge status="cancelled" />)
        expect(screen.getByText('Cancelled')).toBeInTheDocument()
    })

    it('defaults to "Waiting" for unknown status', () => {
        render(<ReportStatusBadge status="something_weird" />)
        expect(screen.getByText('Waiting')).toBeInTheDocument()
    })
})
