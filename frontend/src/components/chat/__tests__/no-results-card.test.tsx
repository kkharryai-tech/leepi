import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { NoResultsCard } from '../no-results-card'

describe('NoResultsCard', () => {
    // ── Card variant (legacy, unchanged) ──────────────────────

    it('renders the no results message', () => {
        render(<NoResultsCard />)
        expect(screen.getByText('No relevant information found')).toBeInTheDocument()
    })

    it('renders upload button when onUploadDocuments provided', () => {
        const onUpload = vi.fn()
        render(<NoResultsCard onUploadDocuments={onUpload} />)
        const btn = screen.getByText('Add sources')
        expect(btn).toBeInTheDocument()
        fireEvent.click(btn)
        expect(onUpload).toHaveBeenCalledOnce()
    })

    it('renders web search button when not enabled', () => {
        const onWebSearch = vi.fn()
        render(<NoResultsCard onEnableWebSearch={onWebSearch} webSearchEnabled={false} />)
        const btn = screen.getByText('Try web search')
        expect(btn).toBeInTheDocument()
        fireEvent.click(btn)
        expect(onWebSearch).toHaveBeenCalledOnce()
    })

    it('hides web search button when already enabled', () => {
        render(<NoResultsCard onEnableWebSearch={vi.fn()} webSearchEnabled={true} />)
        expect(screen.queryByText('Try web search')).not.toBeInTheDocument()
    })

    it('always shows rephrase hint', () => {
        render(<NoResultsCard />)
        expect(screen.getByText('Try rephrasing your question')).toBeInTheDocument()
    })

    it('default variant still shows original heading', () => {
        render(<NoResultsCard />)
        expect(screen.getByText('No relevant information found')).toBeInTheDocument()
        expect(screen.queryByText('General answer')).not.toBeInTheDocument()
    })

    // ── Banner variant (integrated bubble header) ─────────────

    it('banner variant shows "General answer" heading', () => {
        render(<NoResultsCard variant="banner" />)
        expect(screen.getByText('General answer')).toBeInTheDocument()
    })

    it('banner variant does NOT show rephrase hint', () => {
        render(<NoResultsCard variant="banner" />)
        expect(screen.queryByText('Try rephrasing your question')).not.toBeInTheDocument()
    })

    it('banner variant with hasDocuments=true shows "didn\'t match" text', () => {
        render(<NoResultsCard variant="banner" hasDocuments={true} />)
        expect(screen.getByText(/Sources didn't match this query/)).toBeInTheDocument()
    })

    it('banner variant with hasDocuments=false shows clickable "Add sources" CTA', () => {
        const onUpload = vi.fn()
        render(<NoResultsCard variant="banner" hasDocuments={false} onUploadDocuments={onUpload} />)
        const btn = screen.getByText(/Add sources for cited answers/)
        expect(btn).toBeInTheDocument()
        fireEvent.click(btn)
        expect(onUpload).toHaveBeenCalledOnce()
    })

    it('banner variant with no docs and no callback shows fallback text', () => {
        render(<NoResultsCard variant="banner" hasDocuments={false} />)
        expect(screen.getByText(/No sources available/)).toBeInTheDocument()
    })

    it('banner variant without hasDocuments prop defaults to upload CTA when callback provided', () => {
        const onUpload = vi.fn()
        render(<NoResultsCard variant="banner" onUploadDocuments={onUpload} />)
        expect(screen.getByText(/Add sources for cited answers/)).toBeInTheDocument()
    })
})
