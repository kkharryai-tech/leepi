/**
 * Unit tests for ChatInput — default (chat) variant.
 *
 * Covers: rendering, send behavior, disabled state, placeholder.
 */

import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ChatInput } from '../chat-input'

describe('ChatInput', () => {
    const baseProps = {
        value: '',
        onChange: vi.fn(),
        onSend: vi.fn(),
    }

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders textarea with placeholder', () => {
        render(<ChatInput {...baseProps} />)
        expect(screen.getByPlaceholderText(/type a message/i)).toBeInTheDocument()
    })

    it('calls onSend when Enter pressed with text', () => {
        render(<ChatInput {...baseProps} value="Hello AI" />)
        const textarea = screen.getByRole('textbox')
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })
        expect(baseProps.onSend).toHaveBeenCalledWith('Hello AI')
    })

    it('does not call onSend if value is empty', () => {
        render(<ChatInput {...baseProps} value="" />)
        const textarea = screen.getByRole('textbox')
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })
        expect(baseProps.onSend).not.toHaveBeenCalled()
    })

    it('textarea is never disabled even when disabled prop is true', () => {
        render(<ChatInput {...baseProps} value="" disabled />)
        const textarea = screen.getByRole('textbox')
        expect(textarea).not.toBeDisabled()
    })

    it('send button is disabled when disabled prop is true', () => {
        render(<ChatInput {...baseProps} value="text" disabled />)
        const sendButton = screen.getByRole('button', { name: /send/i })
        expect(sendButton).toBeDisabled()
    })
})
