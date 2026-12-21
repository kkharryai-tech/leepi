import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import '@testing-library/jest-dom'
import { MessageBubble } from '../message-bubble'
import { Message } from '@/types/chat'

// Mock framer-motion to avoid animation issues in tests
vi.mock('framer-motion', () => ({
    motion: {
        div: ({ children, ...props }: any) => <div {...props}>{children}</div>,
    },
    AnimatePresence: ({ children }: any) => <>{children}</>,
}))

// Mock the useSubmitFeedback mutation hook
const mockMutateAsync = vi.fn().mockResolvedValue(undefined)
vi.mock('@/hooks/mutations/use-chat-mutations', () => ({
    useSubmitFeedback: () => ({
        mutateAsync: mockMutateAsync,
        isPending: false,
    }),
}))

// Mock citations components
vi.mock('@/components/citations', () => ({
    ResponseWithCitations: ({ response }: any) => <div>{response}</div>,
}))

vi.mock('@/components/citations/CitationPopover', () => ({
    SourceDetailRow: ({ source }: any) => <div>{source.title}</div>,
}))

// Mock popover
vi.mock('@/components/ui/popover', () => ({
    Popover: ({ children }: any) => <div>{children}</div>,
    PopoverTrigger: ({ children }: any) => <div>{children}</div>,
    PopoverContent: ({ children }: any) => <div>{children}</div>,
}))

describe('MessageBubble feedback', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    const assistantMessage: Message = {
        id: 'msg-1',
        role: 'assistant',
        content: 'Hello world',
        feedbackRating: null,
    }

    it('calls submitFeedback with 1 when thumbs up clicked', async () => {
        render(<MessageBubble message={assistantMessage} />)

        const thumbsUp = screen.getByLabelText('Thumbs up')
        fireEvent.click(thumbsUp)

        await waitFor(() => {
            expect(mockMutateAsync).toHaveBeenCalledWith({ messageId: 'msg-1', rating: 1 })
        })
    })

    it('calls submitFeedback with -1 when thumbs down clicked', async () => {
        render(<MessageBubble message={assistantMessage} />)

        const thumbsDown = screen.getByLabelText('Thumbs down')
        fireEvent.click(thumbsDown)

        await waitFor(() => {
            expect(mockMutateAsync).toHaveBeenCalledWith({ messageId: 'msg-1', rating: -1 })
        })
    })

    it('shows thumbs up highlighted when feedbackRating is 1', () => {
        const msg: Message = { ...assistantMessage, feedbackRating: 1 }
        render(<MessageBubble message={msg} />)

        const thumbsUp = screen.getByLabelText('Thumbs up')
        expect(thumbsUp.closest('button')).toHaveClass('text-green-500')
    })

    it('shows thumbs down highlighted when feedbackRating is -1', () => {
        const msg: Message = { ...assistantMessage, feedbackRating: -1 }
        render(<MessageBubble message={msg} />)

        const thumbsDown = screen.getByLabelText('Thumbs down')
        expect(thumbsDown.closest('button')).toHaveClass('text-red-500')
    })

    it('disables buttons while submitting', async () => {
        // Make mutateAsync hang (never resolves)
        mockMutateAsync.mockImplementation(() => new Promise(() => {}))

        render(<MessageBubble message={assistantMessage} />)

        const thumbsUp = screen.getByLabelText('Thumbs up')
        fireEvent.click(thumbsUp)

        // Second click should be blocked by isSubmitting guard
        fireEvent.click(thumbsUp)

        expect(mockMutateAsync).toHaveBeenCalledTimes(1)
    })

    it('does not show feedback buttons for user messages', () => {
        const userMsg: Message = {
            id: 'msg-2',
            role: 'user',
            content: 'Hello',
        }
        render(<MessageBubble message={userMsg} />)

        expect(screen.queryByLabelText('Thumbs up')).not.toBeInTheDocument()
        expect(screen.queryByLabelText('Thumbs down')).not.toBeInTheDocument()
    })

    // ── KB Nudge: banner above answer for no_results ────────────

    it('shows answer text even when confidence is no_results', () => {
        const noResultsMsg: Message = {
            id: 'msg-3',
            role: 'assistant',
            content: 'Tea and coffee are both popular beverages.',
            confidenceScore: 0.1,
            sources: [],
        }
        render(<MessageBubble message={noResultsMsg} />)

        // The answer should still be visible
        expect(screen.getByText('Tea and coffee are both popular beverages.')).toBeInTheDocument()
        // The inline header should appear inside the bubble
        expect(screen.getByText('General answer')).toBeInTheDocument()
    })

    it('does not show KB nudge banner for normal confidence messages', () => {
        const normalMsg: Message = {
            id: 'msg-4',
            role: 'assistant',
            content: 'Based on your document...',
            confidenceScore: 0.8,
            sources: [{ title: 'doc.pdf', type: 'document', documentId: '1', chunkIndex: 0 }],
        }
        render(<MessageBubble message={normalMsg} />)

        expect(screen.queryByText('General web answer')).not.toBeInTheDocument()
    })

    // ── Low confidence: subtle footer (not bold amber banner) ────────────

    it('shows subtle low-confidence footer instead of amber banner', () => {
        const lowConfMsg: Message = {
            id: 'msg-5',
            role: 'assistant',
            content: 'The answer based on limited sources.',
            confidenceScore: 0.4,
            sources: [{ title: 'doc.pdf', type: 'document', documentId: '1', chunkIndex: 0 }],
        }
        render(<MessageBubble message={lowConfMsg} />)

        // Subtle footer text should be present
        expect(screen.getByText('Answer may have limited source coverage')).toBeInTheDocument()
        // Old amber "Low confidence" banner should NOT exist
        expect(screen.queryByText('Low confidence')).not.toBeInTheDocument()
    })

    it('does not show low-confidence footer for normal messages', () => {
        const normalMsg: Message = {
            id: 'msg-6',
            role: 'assistant',
            content: 'High confidence answer.',
            confidenceScore: 0.85,
            sources: [{ title: 'doc.pdf', type: 'document', documentId: '1', chunkIndex: 0 }],
        }
        render(<MessageBubble message={normalMsg} />)

        expect(screen.queryByText('Answer may have limited source coverage')).not.toBeInTheDocument()
    })

    // ── Sources deduplication by documentId ────────────

    it('deduplicates sources by documentId in footer count', () => {
        const msg: Message = {
            id: 'msg-dedup-1',
            role: 'assistant',
            content: 'Answer with multiple chunks from same doc.',
            confidenceScore: 0.8,
            sources: [
                { title: 'walnut_guide_5b75b12a', type: 'document', documentId: 'doc-1', pageNumber: 3 },
                { title: 'walnut_guide_5b75b12a', type: 'document', documentId: 'doc-1', pageNumber: 5 },
                { title: 'walnut_guide_5b75b12a', type: 'document', documentId: 'doc-1', pageNumber: 8 },
                { title: 'nutrition_data_ab12cd34', type: 'document', documentId: 'doc-2', pageNumber: 1 },
                { title: 'nutrition_data_ab12cd34', type: 'document', documentId: 'doc-2', pageNumber: 4 },
                { title: 'nutrition_data_ab12cd34', type: 'document', documentId: 'doc-2', pageNumber: 7 },
                { title: 'nutrition_data_ab12cd34', type: 'document', documentId: 'doc-2', pageNumber: 9 },
            ],
        }
        render(<MessageBubble message={msg} />)
        // Should show "2 sources" (2 unique documentIds), not "7 sources"
        expect(screen.getByText('2 sources')).toBeInTheDocument()
    })

    it('renders deduplicated sources in popover', () => {
        const msg: Message = {
            id: 'msg-dedup-2',
            role: 'assistant',
            content: 'Answer.',
            confidenceScore: 0.8,
            sources: [
                { title: 'walnut_guide_5b75b12a', type: 'document', documentId: 'doc-1', pageNumber: 3 },
                { title: 'walnut_guide_5b75b12a', type: 'document', documentId: 'doc-1', pageNumber: 5 },
                { title: 'other_doc_ef56ab78', type: 'document', documentId: 'doc-2', pageNumber: 1 },
            ],
        }
        render(<MessageBubble message={msg} />)
        // Popover should render 2 SourceDetailRows (mocked as divs with title text)
        // The mock renders source.title directly
        const rows = screen.getAllByText(/walnut_guide|other_doc/)
        expect(rows).toHaveLength(2)
    })

    it('treats sources without documentId as unique entries', () => {
        const msg: Message = {
            id: 'msg-dedup-3',
            role: 'assistant',
            content: 'Answer.',
            confidenceScore: 0.8,
            sources: [
                { title: 'Doc A', type: 'document', documentId: 'doc-1', pageNumber: 1 },
                { title: 'Doc A', type: 'document', documentId: 'doc-1', pageNumber: 2 },
                { title: 'Web Result', type: 'web', url: 'https://example.com' },
                { title: 'Web Result 2', type: 'web', url: 'https://other.com' },
            ],
        }
        render(<MessageBubble message={msg} />)
        // 1 unique doc + 2 web sources (no documentId → each unique)
        expect(screen.getByText('3 sources')).toBeInTheDocument()
    })

    it('shows singular "source" for single deduplicated result', () => {
        const msg: Message = {
            id: 'msg-dedup-4',
            role: 'assistant',
            content: 'Answer.',
            confidenceScore: 0.8,
            sources: [
                { title: 'Doc A', type: 'document', documentId: 'doc-1', pageNumber: 1 },
                { title: 'Doc A', type: 'document', documentId: 'doc-1', pageNumber: 3 },
                { title: 'Doc A', type: 'document', documentId: 'doc-1', pageNumber: 5 },
            ],
        }
        render(<MessageBubble message={msg} />)
        expect(screen.getByText('1 source')).toBeInTheDocument()
    })

    it('does not apply amber border to bubble for low confidence', () => {
        const lowConfMsg: Message = {
            id: 'msg-7',
            role: 'assistant',
            content: 'Low confidence answer.',
            confidenceScore: 0.4,
            sources: [{ title: 'doc.pdf', type: 'document', documentId: '1', chunkIndex: 0 }],
        }
        render(<MessageBubble message={lowConfMsg} />)

        const bubble = screen.getByTestId('message-bubble')
        expect(bubble.className).not.toContain('border-amber')
    })
})
