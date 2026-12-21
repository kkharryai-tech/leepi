import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { WebSearchToggle } from '../web-search-toggle'

describe('WebSearchToggle', () => {
    it('renders with Globe icon and Web label', () => {
        render(<WebSearchToggle enabled={false} onToggle={() => {}} />)
        expect(screen.getByRole('switch')).toBeInTheDocument()
        expect(screen.getByLabelText('Toggle web search')).toBeInTheDocument()
    })

    it('calls onToggle when clicked', () => {
        const onToggle = vi.fn()
        render(<WebSearchToggle enabled={false} onToggle={onToggle} />)
        fireEvent.click(screen.getByRole('switch'))
        expect(onToggle).toHaveBeenCalledOnce()
    })

    it('reflects enabled state via aria-checked', () => {
        const { rerender } = render(<WebSearchToggle enabled={false} onToggle={() => {}} />)
        expect(screen.getByRole('switch')).toHaveAttribute('aria-checked', 'false')

        rerender(<WebSearchToggle enabled={true} onToggle={() => {}} />)
        expect(screen.getByRole('switch')).toHaveAttribute('aria-checked', 'true')
    })

    it('does not call onToggle when disabled', () => {
        const onToggle = vi.fn()
        render(<WebSearchToggle enabled={false} onToggle={onToggle} disabled />)
        fireEvent.click(screen.getByRole('switch'))
        expect(onToggle).not.toHaveBeenCalled()
    })

    it('has disabled attribute when disabled prop is true', () => {
        render(<WebSearchToggle enabled={false} onToggle={() => {}} disabled />)
        expect(screen.getByRole('switch')).toBeDisabled()
    })

    // --- Progressive disclosure tests ---

    it('is hidden when hasDocuments is false', () => {
        render(<WebSearchToggle enabled={false} onToggle={() => {}} hasDocuments={false} />)
        expect(screen.queryByRole('switch')).not.toBeInTheDocument()
    })

    it('is visible when hasDocuments is true', () => {
        render(<WebSearchToggle enabled={false} onToggle={() => {}} hasDocuments={true} />)
        expect(screen.getByRole('switch')).toBeInTheDocument()
    })

    it('is visible when hasDocuments is not provided (backward compat)', () => {
        render(<WebSearchToggle enabled={false} onToggle={() => {}} />)
        expect(screen.getByRole('switch')).toBeInTheDocument()
    })

    // --- First-toggle toast tests ---

    it('calls onFirstEnable when toggling ON for the first time', () => {
        const onFirstEnable = vi.fn()
        const onToggle = vi.fn()
        render(
            <WebSearchToggle
                enabled={false}
                onToggle={onToggle}
                onFirstEnable={onFirstEnable}
            />
        )
        fireEvent.click(screen.getByRole('switch'))
        expect(onToggle).toHaveBeenCalledOnce()
        expect(onFirstEnable).toHaveBeenCalledOnce()
    })

    it('does not call onFirstEnable when already enabled (toggling OFF)', () => {
        const onFirstEnable = vi.fn()
        render(
            <WebSearchToggle
                enabled={true}
                onToggle={() => {}}
                onFirstEnable={onFirstEnable}
            />
        )
        fireEvent.click(screen.getByRole('switch'))
        expect(onFirstEnable).not.toHaveBeenCalled()
    })
})
