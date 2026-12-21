import { describe, it, expect, vi, beforeEach } from 'vitest'
import { useChat } from '../chat-store'
import api from '@/lib/api'
import { toast } from 'sonner'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
    }
}))

vi.mock('sonner', () => ({
    toast: {
        success: vi.fn(),
        error: vi.fn(),
    }
}))

// Mock query-client for cache invalidation in createSession
vi.mock('@/lib/query-client', () => ({
    getQueryClient: () => ({
        invalidateQueries: vi.fn(),
    }),
}))

vi.mock('@/lib/query-keys', () => ({
    queryKeys: {
        chat: {
            sessions: () => ['chat', 'sessions'],
        },
    },
}))

describe('chat-store', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        useChat.setState({
            sessions: [],
            currentSessionId: null,
            messages: [],
            isStreaming: false,
            isLoading: false,
            error: null,
            selectedDocumentIds: [],
        })
    })

    // =====================
    // selectedDocumentIds
    // =====================

    describe('selectedDocumentIds', () => {
        it('initializes as empty array', () => {
            expect(useChat.getState().selectedDocumentIds).toEqual([])
        })

        it('setSelectedDocumentIds sets IDs correctly', () => {
            useChat.getState().setSelectedDocumentIds(['doc-1', 'doc-2'])
            expect(useChat.getState().selectedDocumentIds).toEqual(['doc-1', 'doc-2'])
        })

        it('setSelectedDocumentIds replaces previous selection', () => {
            useChat.getState().setSelectedDocumentIds(['doc-1'])
            useChat.getState().setSelectedDocumentIds(['doc-2', 'doc-3'])
            expect(useChat.getState().selectedDocumentIds).toEqual(['doc-2', 'doc-3'])
        })

        it('setSelectedDocumentIds clears with empty array', () => {
            useChat.getState().setSelectedDocumentIds(['doc-1', 'doc-2'])
            useChat.getState().setSelectedDocumentIds([])
            expect(useChat.getState().selectedDocumentIds).toEqual([])
        })
    })

    // =====================
    // sendMessage with documentIds
    // =====================

    describe('sendMessage with documentIds', () => {
        it('sends documentIds when documents are selected', async () => {
            const mockSession = { id: 'session-1', title: 'Test' }
            ;(api.post as any)
                .mockResolvedValueOnce({ data: mockSession }) // createSession
                .mockResolvedValueOnce({ data: { id: 'msg-1', role: 'assistant', content: 'Response' } })

            useChat.setState({ selectedDocumentIds: ['doc-1', 'doc-2'] })

            await useChat.getState().sendMessage('Hello')

            // Second call is sendMessage
            const sendCall = (api.post as any).mock.calls[1]
            expect(sendCall[0]).toBe(`/chat/sessions/session-1/messages`)
            expect(sendCall[1]).toEqual(
                expect.objectContaining({
                    content: 'Hello',
                    documentIds: ['doc-1', 'doc-2'],
                })
            )
        })

        it('does NOT send documentIds when none are selected', async () => {
            const mockSession = { id: 'session-2', title: 'Test' }
            ;(api.post as any)
                .mockResolvedValueOnce({ data: mockSession })
                .mockResolvedValueOnce({ data: { id: 'msg-2', role: 'assistant', content: 'Reply' } })

            useChat.setState({ selectedDocumentIds: [] })

            await useChat.getState().sendMessage('Hello')

            const sendCall = (api.post as any).mock.calls[1]
            expect(sendCall[1]).toEqual({
                content: 'Hello',
                stream: false,
            })
            expect(sendCall[1]).not.toHaveProperty('documentIds')
        })

        it('uses existing session when currentSessionId is set', async () => {
            ;(api.post as any).mockResolvedValue({
                data: { id: 'msg-3', role: 'assistant', content: 'Answer' }
            })

            useChat.setState({
                currentSessionId: 'existing-session',
                selectedDocumentIds: ['doc-5'],
            })

            await useChat.getState().sendMessage('Question?')

            expect(api.post).toHaveBeenCalledTimes(1) // No createSession call
            expect(api.post).toHaveBeenCalledWith(
                '/chat/sessions/existing-session/messages',
                expect.objectContaining({
                    content: 'Question?',
                    documentIds: ['doc-5'],
                }),
                { timeout: 60000 }
            )
        })

        it('does not send empty messages', async () => {
            await useChat.getState().sendMessage('')
            await useChat.getState().sendMessage('   ')

            expect(api.post).not.toHaveBeenCalled()
        })

        it('adds user message optimistically before API call', async () => {
            let resolvePost: any
            ;(api.post as any).mockImplementation(() =>
                new Promise((resolve) => { resolvePost = resolve })
            )

            useChat.setState({ currentSessionId: 'sess-1' })

            const promise = useChat.getState().sendMessage('Hello')

            // User message should appear immediately
            const msgs = useChat.getState().messages
            expect(msgs).toHaveLength(1)
            expect(msgs[0].role).toBe('user')
            expect(msgs[0].content).toBe('Hello')
            expect(useChat.getState().isStreaming).toBe(true)

            resolvePost({ data: { id: 'ai-1', role: 'assistant', content: 'Hi' } })
            await promise

            expect(useChat.getState().messages).toHaveLength(2)
            expect(useChat.getState().isStreaming).toBe(false)
        })
    })

    // =====================
    // createSession
    // =====================

    describe('createSession', () => {
        it('creates session and returns it', async () => {
            const mockSession = { id: 's1', title: 'New' }
            ;(api.post as any).mockResolvedValue({ data: mockSession })

            const result = await useChat.getState().createSession('New')

            expect(api.post).toHaveBeenCalledWith('/chat/sessions', { title: 'New' })
            expect(result).toEqual(mockSession)
            expect(useChat.getState().currentSessionId).toBe('s1')
        })

        it('sets currentSessionId on success', async () => {
            ;(api.post as any).mockResolvedValue({ data: { id: 'new', title: 'New' } })

            await useChat.getState().createSession('New')

            expect(useChat.getState().currentSessionId).toBe('new')
        })

        it('returns null and toasts on failure', async () => {
            ;(api.post as any).mockRejectedValue(new Error('fail'))

            const result = await useChat.getState().createSession('Test')

            expect(result).toBeNull()
            expect(toast.error).toHaveBeenCalledWith('Failed to create new chat session')
        })
    })

    // =====================
    // loadSession
    // =====================

    describe('loadSession', () => {
        it('loads messages and maps citations to sources', async () => {
            const apiMessages = [
                {
                    id: 'msg-1',
                    role: 'user',
                    content: 'Question',
                    created_at: '2024-01-01T00:00:00Z',
                },
                {
                    id: 'msg-2',
                    role: 'assistant',
                    content: 'Answer with [1]',
                    created_at: '2024-01-01T00:01:00Z',
                    citations: [
                        {
                            documentTitle: 'Climate Report',
                            text: 'The temperature rose by 2 degrees',
                            relevanceScore: 0.95,
                            documentId: 'doc-1',
                        }
                    ],
                },
            ]
            ;(api.get as any).mockResolvedValue({ data: { items: apiMessages } })

            await useChat.getState().loadSession('sess-1')

            const messages = useChat.getState().messages
            expect(messages).toHaveLength(2)

            // User message — no sources
            expect(messages[0].sources).toBeUndefined()

            // Assistant message — citations mapped to SourceAttribution
            expect(messages[1].sources).toHaveLength(1)
            expect(messages[1].sources![0]).toEqual({
                type: 'document',
                title: 'Climate Report',
                snippet: 'The temperature rose by 2 degrees',
                relevanceScore: 0.95,
                documentId: 'doc-1',
                pageNumber: undefined,
                url: '/documents/doc-1',
            })
        })

        it('handles messages with empty citations', async () => {
            ;(api.get as any).mockResolvedValue({
                data: {
                    items: [{ id: 'm1', role: 'assistant', content: 'No sources', citations: [] }]
                }
            })

            await useChat.getState().loadSession('s1')

            expect(useChat.getState().messages[0].sources).toBeUndefined()
        })

        it('sets currentSessionId', async () => {
            ;(api.get as any).mockResolvedValue({ data: { items: [] } })

            await useChat.getState().loadSession('sess-42')

            expect(useChat.getState().currentSessionId).toBe('sess-42')
        })
    })

    // =====================
    // clearCurrentSession
    // =====================

    describe('clearCurrentSession', () => {
        it('clears session ID and messages', () => {
            useChat.setState({
                currentSessionId: 'sess-1',
                messages: [{ id: '1', role: 'user', content: 'hi' }],
            })

            useChat.getState().clearCurrentSession()

            expect(useChat.getState().currentSessionId).toBeNull()
            expect(useChat.getState().messages).toEqual([])
        })
    })

    // =====================
    // mapApiMessage feedbackRating
    // =====================

    describe('mapApiMessage feedbackRating', () => {
        it('maps feedback_rating from API response', async () => {
            ;(api.get as any).mockResolvedValueOnce({
                data: {
                    items: [{
                        id: 'msg-1', role: 'assistant', content: 'Hi',
                        feedback_rating: -1, citations: [],
                    }],
                },
            })

            await useChat.getState().loadSession('session-1')

            const msg = useChat.getState().messages.find(m => m.id === 'msg-1')
            expect(msg?.feedbackRating).toBe(-1)
        })

        it('maps null feedback_rating as null', async () => {
            ;(api.get as any).mockResolvedValueOnce({
                data: {
                    items: [{
                        id: 'msg-2', role: 'assistant', content: 'Hi',
                        feedback_rating: null, citations: [],
                    }],
                },
            })

            await useChat.getState().loadSession('session-1')

            const msg = useChat.getState().messages.find(m => m.id === 'msg-2')
            expect(msg?.feedbackRating).toBeNull()
        })
    })
})
