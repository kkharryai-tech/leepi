/**
 * Integration tests for ChatInput with attachment system.
 *
 * Covers: attachment menu rendering, chips display, backwards compatibility
 * when attachmentProps omitted, send with attachments, disabled state.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ChatInput } from '../chat-input'
import type { Attachment } from '@/hooks/use-file-attachment'

const mockAttachments: Attachment[] = [
    {
        id: 'att_1',
        name: 'report.pdf',
        type: 'file',
        status: 'ready',
        documentId: 'doc-1',
    },
    {
        id: 'att_2',
        name: 'example.com/article',
        type: 'url',
        status: 'processing',
        sourceUrl: 'https://example.com/article',
    },
]

describe('ChatInput with Attachments', () => {
    const baseProps = {
        value: '',
        onChange: vi.fn(),
        onSend: vi.fn(),
    }

    const attachmentProps = {
        attachments: mockAttachments,
        onFilesSelected: vi.fn(),
        onUrlSubmitted: vi.fn(),
        onRemoveAttachment: vi.fn(),
        onOpenDocSelector: vi.fn(),
        urlLoading: false,
    }

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('should render without attachment menu when attachmentProps omitted', () => {
        render(<ChatInput {...baseProps} />)

        // Textarea should render
        expect(screen.getByRole('textbox')).toBeInTheDocument()

        // No "+" attach button
        expect(screen.queryByRole('button', { name: /attach/i })).not.toBeInTheDocument()
    })

    it('should render attachment menu when attachmentProps provided', () => {
        render(
            <ChatInput
                {...baseProps}
                attachmentProps={{ ...attachmentProps, attachments: [] }}
            />
        )

        // "+" button should be visible
        expect(screen.getByRole('button', { name: /attach/i })).toBeInTheDocument()
    })

    it('should render attachment chips when attachments exist', () => {
        render(
            <ChatInput {...baseProps} attachmentProps={attachmentProps} />
        )

        // Both attachment names should be visible
        expect(screen.getByText('report.pdf')).toBeInTheDocument()
        expect(screen.getByText('example.com/article')).toBeInTheDocument()
    })

    it('should not render chips when attachments array is empty', () => {
        render(
            <ChatInput
                {...baseProps}
                attachmentProps={{ ...attachmentProps, attachments: [] }}
            />
        )

        expect(screen.queryByText('report.pdf')).not.toBeInTheDocument()
    })

    it('should call onRemoveAttachment when chip X is clicked', async () => {
        render(
            <ChatInput {...baseProps} attachmentProps={attachmentProps} />
        )

        const removeButtons = screen.getAllByRole('button', { name: /remove/i })
        await userEvent.click(removeButtons[0])

        expect(attachmentProps.onRemoveAttachment).toHaveBeenCalledWith('att_1')
    })

    it('should call onSend when Enter pressed with text', async () => {
        render(
            <ChatInput
                {...baseProps}
                value="Hello world"
                attachmentProps={attachmentProps}
            />
        )

        const textarea = screen.getByRole('textbox')
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        expect(baseProps.onSend).toHaveBeenCalledWith('Hello world')
    })

    it('should not call onSend when Enter pressed with empty text', () => {
        render(
            <ChatInput
                {...baseProps}
                value=""
                attachmentProps={attachmentProps}
            />
        )

        const textarea = screen.getByRole('textbox')
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        expect(baseProps.onSend).not.toHaveBeenCalled()
    })

    it('should disable attachment menu when disabled', () => {
        render(
            <ChatInput
                {...baseProps}
                disabled
                attachmentProps={{ ...attachmentProps, attachments: [] }}
            />
        )

        const attachBtn = screen.getByRole('button', { name: /attach/i })
        expect(attachBtn).toBeDisabled()
    })

    it('should show send button in correct state', () => {
        render(
            <ChatInput
                {...baseProps}
                value="Some text"
                attachmentProps={attachmentProps}
            />
        )

        const sendButton = screen.getByRole('button', { name: /send/i })
        expect(sendButton).not.toBeDisabled()
    })

    it('textarea remains editable when disabled prop is true', () => {
        render(
            <ChatInput
                {...baseProps}
                disabled
                attachmentProps={{ ...attachmentProps, attachments: [] }}
            />
        )

        const textarea = screen.getByRole('textbox')
        expect(textarea).not.toBeDisabled()
    })

    it('send button is disabled when disabled prop is true', () => {
        render(
            <ChatInput
                {...baseProps}
                value="Some text"
                disabled
                attachmentProps={attachmentProps}
            />
        )

        const sendButton = screen.getByRole('button', { name: /send/i })
        expect(sendButton).toBeDisabled()
    })

    it('should not call onSend when disabled even with text', () => {
        render(
            <ChatInput
                {...baseProps}
                value="Hello"
                disabled
                attachmentProps={attachmentProps}
            />
        )

        const textarea = screen.getByRole('textbox')
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        expect(baseProps.onSend).not.toHaveBeenCalled()
    })
})
