/**
 * Tests for ChatInput — studio variant.
 *
 * Covers: single-line input, rotating placeholder, text submit button,
 * loading state, keyboard submit, no hints/footer, input never disabled.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { ChatInput } from '../chat-input'

// Mock hooks used by studio variant
vi.mock('@/hooks/use-rotating-placeholder', () => ({
    useRotatingPlaceholder: () => 'Extract key dates and generate a timeline...',
}))

vi.mock('@/hooks/use-hotkey', () => ({
    useHotkey: vi.fn(),
}))

vi.mock('@/components/ui/shortcut-tooltip', () => ({
    ShortcutTooltip: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}))

describe('ChatInput — studio variant', () => {
    const baseProps = {
        value: '',
        onChange: vi.fn(),
        onSend: vi.fn(),
        variant: 'studio' as const,
    }

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders single-line input when variant=studio', () => {
        render(<ChatInput {...baseProps} />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        expect(input).toBeInTheDocument()
        expect(input.tagName).toBe('INPUT')
        expect(input).toHaveAttribute('type', 'text')
    })

    it('shows rotating placeholder when variant=studio and value is empty', () => {
        render(<ChatInput {...baseProps} />)
        expect(screen.getByTestId('rotating-placeholder')).toBeInTheDocument()
        expect(screen.getByText('Extract key dates and generate a timeline...')).toBeInTheDocument()
    })

    it('hides rotating placeholder when value is not empty', () => {
        render(<ChatInput {...baseProps} value="Some text" />)
        expect(screen.queryByTestId('rotating-placeholder')).not.toBeInTheDocument()
    })

    it('submit button shows custom text', () => {
        render(<ChatInput {...baseProps} submitButtonText="Generate & Run" />)
        expect(screen.getByText('Generate & Run')).toBeInTheDocument()
    })

    it('submit button shows loading text when disabled', () => {
        render(
            <ChatInput
                {...baseProps}
                value="test"
                disabled
                submitButtonText="Generate & Run"
                submitButtonLoadingText="Generating..."
            />
        )
        expect(screen.getByText('Generating...')).toBeInTheDocument()
    })

    it('Enter submits in studio mode', () => {
        render(<ChatInput {...baseProps} value="Build a report" />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        fireEvent.keyDown(input, { key: 'Enter', shiftKey: false })
        expect(baseProps.onSend).toHaveBeenCalledWith('Build a report')
    })

    it('no keyboard hints in studio mode', () => {
        render(<ChatInput {...baseProps} value="test" />)
        expect(screen.queryByText('Send')).not.toBeInTheDocument()
        expect(screen.queryByText('New line')).not.toBeInTheDocument()
    })

    it('no helper footer in studio mode', () => {
        render(<ChatInput {...baseProps} />)
        expect(screen.queryByText(/leepi\.ai can make mistakes/i)).not.toBeInTheDocument()
    })

    it('input is not disabled when disabled prop is true in studio mode', () => {
        render(<ChatInput {...baseProps} disabled />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        expect(input).not.toBeDisabled()
    })

    it('does not submit when disabled', () => {
        render(<ChatInput {...baseProps} value="test" disabled />)
        const input = screen.getByRole('textbox', { name: /studio prompt/i })
        fireEvent.keyDown(input, { key: 'Enter', shiftKey: false })
        expect(baseProps.onSend).not.toHaveBeenCalled()
    })
})
