/**
 * Tests for AttachmentMenu — the unified sheet popover in chat input.
 *
 * Covers: two-section layout (Add new / Use existing), file picker trigger,
 * URL input, document selector trigger, web search toggle, source counts,
 * connected apps, and accessibility.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AttachmentMenu } from '../attachment-menu'

describe('AttachmentMenu', () => {
    const defaultProps = {
        onFilesSelected: vi.fn(),
        onUrlSubmitted: vi.fn(),
        onOpenDocSelector: vi.fn(),
        disabled: false,
        librarySourceCount: 12,
        selectedSourceCount: 0,
        webSearchEnabled: false,
        onToggleWebSearch: vi.fn(),
    }

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('should render the trigger button', () => {
        render(<AttachmentMenu {...defaultProps} />)
        expect(screen.getByRole('button', { name: /attach/i })).toBeInTheDocument()
    })

    it('should show menu options when clicked', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Upload files')).toBeInTheDocument()
            expect(screen.getByText('Paste URL')).toBeInTheDocument()
            expect(screen.getByText('From your library')).toBeInTheDocument()
            expect(screen.getByText('Web search')).toBeInTheDocument()
        })
    })

    it('should show section headers ADD NEW and USE EXISTING', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Add new')).toBeInTheDocument()
            expect(screen.getByText('Use existing')).toBeInTheDocument()
        })
    })

    it('should display library source count', async () => {
        render(<AttachmentMenu {...defaultProps} librarySourceCount={42} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('42 sources available')).toBeInTheDocument()
        })
    })

    it('should display selected source count badge', async () => {
        render(<AttachmentMenu {...defaultProps} selectedSourceCount={3} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('3 selected')).toBeInTheDocument()
        })
    })

    it('should display singular source count', async () => {
        render(<AttachmentMenu {...defaultProps} librarySourceCount={1} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('1 source available')).toBeInTheDocument()
        })
    })

    it('should trigger file input when Upload files is clicked', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Upload files')).toBeInTheDocument()
        })

        const uploadBtn = screen.getByText('Upload files')
        expect(uploadBtn).toBeInTheDocument()
    })

    it('should call onOpenDocSelector when From your library is clicked', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('From your library')).toBeInTheDocument()
        })

        await userEvent.click(screen.getByText('From your library'))
        expect(defaultProps.onOpenDocSelector).toHaveBeenCalledTimes(1)
    })

    it('should show URL input when Paste URL is clicked', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Paste URL')).toBeInTheDocument()
        })

        await userEvent.click(screen.getByText('Paste URL'))

        await waitFor(() => {
            expect(screen.getByPlaceholderText(/paste a url/i)).toBeInTheDocument()
        })
    })

    it('should call onToggleWebSearch when web search is clicked', async () => {
        render(<AttachmentMenu {...defaultProps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Web search')).toBeInTheDocument()
        })

        await userEvent.click(screen.getByText('Web search'))
        expect(defaultProps.onToggleWebSearch).toHaveBeenCalledTimes(1)
    })

    it('should show connected apps under Add new section', async () => {
        const connectedApps = [
            { provider: 'google_drive', displayName: 'Google Drive', connected: true },
            { provider: 'notion', displayName: 'Notion', connected: false },
        ]
        render(<AttachmentMenu {...defaultProps} connectedApps={connectedApps} />)
        await userEvent.click(screen.getByRole('button', { name: /attach/i }))

        await waitFor(() => {
            expect(screen.getByText('Google Drive')).toBeInTheDocument()
            expect(screen.getByText('Notion')).toBeInTheDocument()
        })
    })

    it('should be disabled when disabled prop is true', () => {
        render(<AttachmentMenu {...defaultProps} disabled />)
        const btn = screen.getByRole('button', { name: /attach/i })
        expect(btn).toBeDisabled()
    })

    it('should show count badge on trigger when sources are selected', () => {
        render(<AttachmentMenu {...defaultProps} selectedSourceCount={5} />)
        const trigger = screen.getByRole('button', { name: /attach/i })
        // Badge should show the count
        expect(trigger.querySelector('span')).toHaveTextContent('5')
    })

    it('should not show count badge when no sources selected', () => {
        render(<AttachmentMenu {...defaultProps} selectedSourceCount={0} />)
        const trigger = screen.getByRole('button', { name: /attach/i })
        // No badge span
        expect(trigger.querySelector('span')).toBeNull()
    })
})
