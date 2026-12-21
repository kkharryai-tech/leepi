import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { ConfidenceShield } from '../confidence-shield'

describe('ConfidenceShield', () => {
    it('renders green shield when documentIds is non-empty', () => {
        render(<ConfidenceShield documentIds={['doc1', 'doc2']} />)
        expect(screen.getByText(/Sourced from your 2 documents/)).toBeInTheDocument()
    })

    it('renders gray shield when documentIds is empty', () => {
        render(<ConfidenceShield documentIds={[]} />)
        expect(screen.getByText(/Generated from AI knowledge/)).toBeInTheDocument()
    })

    it('renders gray shield when documentIds is undefined', () => {
        render(<ConfidenceShield />)
        expect(screen.getByText(/Generated from AI knowledge/)).toBeInTheDocument()
    })

    it('shows singular "document" for 1 doc', () => {
        render(<ConfidenceShield documentIds={['doc1']} />)
        expect(screen.getByText(/Sourced from your 1 document$/)).toBeInTheDocument()
    })
})
