/**
 * Tests for AttachmentChips — shows attached files/URLs as removable chips.
 *
 * Covers: rendering different types, remove action, empty state,
 * status indicators, and brand color alignment.
 */

import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AttachmentChips } from '../attachment-chips'
import type { Attachment } from '@/hooks/use-file-attachment'

const mockAttachments: Attachment[] = [
    {
        id: 'att_1',
        name: 'report.pdf',
        type: 'file',
        status: 'uploading',
        size: 1024000,
        mimeType: 'application/pdf',
    },
    {
        id: 'att_2',
        name: 'example.com/article',
        type: 'url',
        status: 'processing',
        sourceUrl: 'https://example.com/article',
    },
    {
        id: 'att_3',
        name: 'youtube.com/watch?v=abc',
        type: 'youtube',
        status: 'ready',
        sourceUrl: 'https://youtube.com/watch?v=abc',
        documentId: 'doc-789',
    },
]

describe('AttachmentChips', () => {
    it('should render nothing when no attachments', () => {
        const { container } = render(
            <AttachmentChips attachments={[]} onRemove={vi.fn()} />
        )
        expect(container.firstChild).toBeNull()
    })

    it('should render a chip for each attachment', () => {
        render(
            <AttachmentChips attachments={mockAttachments} onRemove={vi.fn()} />
        )

        expect(screen.getByText('report.pdf')).toBeInTheDocument()
        expect(screen.getByText('example.com/article')).toBeInTheDocument()
        expect(screen.getByText('youtube.com/watch?v=abc')).toBeInTheDocument()
    })

    it('should call onRemove with attachment id when X is clicked', async () => {
        const onRemove = vi.fn()
        render(
            <AttachmentChips attachments={mockAttachments} onRemove={onRemove} />
        )

        const removeButtons = screen.getAllByRole('button', { name: /remove/i })
        await userEvent.click(removeButtons[0])

        expect(onRemove).toHaveBeenCalledWith('att_1')
    })

    it('should show upload indicator for uploading status', () => {
        render(
            <AttachmentChips
                attachments={[mockAttachments[0]]}
                onRemove={vi.fn()}
            />
        )

        // Should have a spinning indicator
        expect(screen.getByTestId('attachment-status-uploading')).toBeInTheDocument()
    })

    it('should show appropriate icon for each type', () => {
        render(
            <AttachmentChips attachments={mockAttachments} onRemove={vi.fn()} />
        )

        expect(screen.getByTestId('attachment-icon-file')).toBeInTheDocument()
        expect(screen.getByTestId('attachment-icon-url')).toBeInTheDocument()
        expect(screen.getByTestId('attachment-icon-youtube')).toBeInTheDocument()
    })

    it('should show processing spinner for processing status', () => {
        const processingAtt: Attachment[] = [{
            id: 'att_proc',
            name: 'processing.pdf',
            type: 'file',
            status: 'processing',
            documentId: 'doc-1',
        }]
        render(
            <AttachmentChips attachments={processingAtt} onRemove={vi.fn()} />
        )

        expect(screen.getByTestId('attachment-status-processing')).toBeInTheDocument()
    })

    it('should show ready checkmark for ready status', () => {
        const readyAtt: Attachment[] = [{
            id: 'att_ready',
            name: 'done.pdf',
            type: 'file',
            status: 'ready',
            documentId: 'doc-2',
        }]
        render(
            <AttachmentChips attachments={readyAtt} onRemove={vi.fn()} />
        )

        expect(screen.getByTestId('attachment-status-ready')).toBeInTheDocument()
    })

    it('should show both processing and ready indicators for mixed statuses', () => {
        const mixedAtts: Attachment[] = [
            {
                id: 'att_p',
                name: 'uploading.pdf',
                type: 'file',
                status: 'uploading',
            },
            {
                id: 'att_proc',
                name: 'processing.pdf',
                type: 'file',
                status: 'processing',
                documentId: 'doc-1',
            },
            {
                id: 'att_r',
                name: 'ready.pdf',
                type: 'file',
                status: 'ready',
                documentId: 'doc-2',
            },
        ]
        render(
            <AttachmentChips attachments={mixedAtts} onRemove={vi.fn()} />
        )

        expect(screen.getByTestId('attachment-status-uploading')).toBeInTheDocument()
        expect(screen.getByTestId('attachment-status-processing')).toBeInTheDocument()
        expect(screen.getByTestId('attachment-status-ready')).toBeInTheDocument()
    })

    it('should render error icon for error status', () => {
        const errorAtt: Attachment[] = [{
            id: 'att_err',
            name: 'failed.pdf',
            type: 'file',
            status: 'error',
        }]
        render(
            <AttachmentChips attachments={errorAtt} onRemove={vi.fn()} />
        )

        expect(screen.getByTestId('attachment-status-error')).toBeInTheDocument()
    })

    it('should show error message as title tooltip on error chip', () => {
        const errorAtt: Attachment[] = [{
            id: 'att_err',
            name: 'blocked.pdf',
            type: 'url',
            status: 'error',
            errorMessage: 'This website blocked access.',
        }]
        render(
            <AttachmentChips attachments={errorAtt} onRemove={vi.fn()} />
        )

        // The chip container should have a title attribute with the error message
        const chip = screen.getByText('blocked.pdf').closest('[title]')
        expect(chip).toHaveAttribute('title', 'This website blocked access.')
    })
})
