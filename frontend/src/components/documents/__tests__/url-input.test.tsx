import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { UrlInput } from '../url-input'

describe('UrlInput', () => {
    const onIngested = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders URL input field and submit button', () => {
        render(<UrlInput onIngested={onIngested} />)
        expect(screen.getByPlaceholderText(/https:\/\//)).toBeInTheDocument()
        expect(screen.getByText('Ingest URL')).toBeInTheDocument()
    })

    it('disables submit button when URL is empty', () => {
        render(<UrlInput onIngested={onIngested} />)
        expect(screen.getByText('Ingest URL')).toBeDisabled()
    })

    it('enables submit button when URL is entered', () => {
        render(<UrlInput onIngested={onIngested} />)
        const input = screen.getByPlaceholderText(/https:\/\//)
        fireEvent.change(input, { target: { value: 'https://example.com' } })
        expect(screen.getByText('Ingest URL')).not.toBeDisabled()
    })

    it('shows loading state during ingestion', async () => {
        // Mock the api call to hang
        const onIngestedSlow = vi.fn(() => new Promise(() => {}))
        render(<UrlInput onIngested={onIngestedSlow} loading={true} />)
        expect(screen.getByText('Ingesting...')).toBeInTheDocument()
    })

    it('calls onIngested with URL when submitted', () => {
        render(<UrlInput onIngested={onIngested} />)
        const input = screen.getByPlaceholderText(/https:\/\//)
        fireEvent.change(input, { target: { value: 'https://example.com/article' } })
        fireEvent.click(screen.getByText('Ingest URL'))
        expect(onIngested).toHaveBeenCalledWith('https://example.com/article')
    })

    it('disables when disabled prop is true', () => {
        render(<UrlInput onIngested={onIngested} disabled={true} />)
        const input = screen.getByPlaceholderText(/https:\/\//)
        expect(input).toBeDisabled()
        expect(screen.getByText('Ingest URL')).toBeDisabled()
    })
})
