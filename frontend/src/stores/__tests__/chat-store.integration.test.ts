/**
 * Chat Store — Extended Integration Tests
 *
 * Tests citation mapping (SourceAttribution), guardrail error handling,
 * and edge cases not covered by the base test file.
 */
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

describe('chat-store integration', () => {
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
    // Citation mapping to SourceAttribution
    // =====================

    describe('citation mapping (SourceAttribution)', () => {
        it('maps backend citations to SourceAttribution with all fields', async () => {
            const apiResponse = {
                id: 'msg-1',
                role: 'assistant',
                content: 'Arctic temps rose [1]',
                citations: [
                    {
                        documentTitle: 'Climate Report',
                        text: 'Temperature rose by 2.3°C over four decades',
                        relevanceScore: 0.95,
                        documentId: 'doc-climate',
                        pageNumber: 7,
                    },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('What temperature changes occurred?')

            const messages = useChat.getState().messages
            const aiMsg = messages.find(m => m.role === 'assistant')
            expect(aiMsg).toBeDefined()
            expect(aiMsg!.sources).toHaveLength(1)
            expect(aiMsg!.sources![0]).toEqual({
                type: 'document',
                title: 'Climate Report',
                snippet: 'Temperature rose by 2.3°C over four decades',
                relevanceScore: 0.95,
                documentId: 'doc-climate',
                pageNumber: 7,
                url: '/documents/doc-climate',
            })
        })

        it('maps multiple citations in order', async () => {
            const apiResponse = {
                id: 'msg-2',
                role: 'assistant',
                content: 'Arctic [1] and Antarctic [2] both affected',
                citations: [
                    {
                        documentTitle: 'Arctic Study',
                        text: 'Arctic warming at 4x rate',
                        relevanceScore: 0.92,
                        documentId: 'doc-arctic',
                        pageNumber: 3,
                    },
                    {
                        documentTitle: 'Antarctic Report',
                        text: 'Ice shelf collapse accelerating',
                        relevanceScore: 0.88,
                        documentId: 'doc-antarctic',
                        pageNumber: 12,
                    },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Climate impact?')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources).toHaveLength(2)
            expect(aiMsg!.sources![0].title).toBe('Arctic Study')
            expect(aiMsg!.sources![1].title).toBe('Antarctic Report')
        })

        // FIX: mapApiMessage (chat-store.ts:53) resolves citation titles via the
        // chain: c.documentTitle || c.title || 'Unknown Source'. The old test
        // used `documentName` which is NOT in that chain, so the mapper fell
        // through to 'Unknown Source'. Updated to use `title` — the second
        // field in the fallback chain — to correctly test the fallback path
        // when `documentTitle` is missing.
        it('falls back to title when documentTitle is missing', async () => {
            const apiResponse = {
                id: 'msg-3',
                role: 'assistant',
                content: 'Answer [1]',
                citations: [
                    {
                        title: 'Fallback Name',
                        text: 'Some text',
                        relevanceScore: 0.7,
                        documentId: 'doc-x',
                    },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources![0].title).toBe('Fallback Name')
        })

        it('uses "Unknown Source" when both title fields are missing', async () => {
            const apiResponse = {
                id: 'msg-4',
                role: 'assistant',
                content: 'Answer [1]',
                citations: [
                    {
                        text: 'Some text',
                        relevanceScore: 0.5,
                        documentId: 'doc-y',
                    },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources![0].title).toBe('Unknown Source')
        })

        it('sets url to undefined when documentId is missing', async () => {
            const apiResponse = {
                id: 'msg-5',
                role: 'assistant',
                content: 'Answer [1]',
                citations: [
                    {
                        documentTitle: 'No ID Doc',
                        text: 'Content',
                        relevanceScore: 0.6,
                    },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources![0].url).toBeUndefined()
            expect(aiMsg!.sources![0].documentId).toBeUndefined()
        })

        it('returns undefined sources when citations array is empty', async () => {
            const apiResponse = {
                id: 'msg-6',
                role: 'assistant',
                content: 'No citations here',
                citations: [],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources).toBeUndefined()
        })

        it('returns undefined sources when citations field is absent', async () => {
            const apiResponse = {
                id: 'msg-7',
                role: 'assistant',
                content: 'No citations field at all',
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources).toBeUndefined()
        })

        it('always sets type to "document" for chat citations', async () => {
            const apiResponse = {
                id: 'msg-8',
                role: 'assistant',
                content: '[1] [2]',
                citations: [
                    { documentTitle: 'A', text: 'a', relevanceScore: 0.9, documentId: 'd1' },
                    { documentTitle: 'B', text: 'b', relevanceScore: 0.8, documentId: 'd2' },
                ],
            }
            ;(api.post as any).mockResolvedValue({ data: apiResponse })
            useChat.setState({ currentSessionId: 'sess-1' })

            await useChat.getState().sendMessage('Test')

            const aiMsg = useChat.getState().messages.find(m => m.role === 'assistant')
            expect(aiMsg!.sources!.every(s => s.type === 'document')).toBe(true)
        })
    })

    // =====================
    // Guardrail error handling
    // =====================

    describe('guardrail error handling', () => {
        beforeEach(() => {
            useChat.setState({ currentSessionId: 'sess-1' })
        })

        it('handles hallucination guardrail block (422)', async () => {
            ;(api.post as any).mockRejectedValue({
                response: {
                    status: 422,
                    data: {
                        error: 'guardrail_blocked',
                        guardrail_type: 'hallucination',
                        message: 'Not enough citations in context',
                    },
                },
            })

            await useChat.getState().sendMessage('Question?')

            expect(toast.error).toHaveBeenCalledWith('Response Quality Check', {
                description: 'Not enough citations in context. Try refining your query or being more specific.',
            })

            // System message added to chat
            const msgs = useChat.getState().messages
            const systemMsg = msgs.find(m => m.role === 'system')
            expect(systemMsg).toBeDefined()
            expect(systemMsg!.content).toContain('Response blocked')
        })

        it('handles relevance guardrail block (422)', async () => {
            ;(api.post as any).mockRejectedValue({
                response: {
                    status: 422,
                    data: {
                        error: 'guardrail_blocked',
                        guardrail_type: 'relevance',
                        message: 'Query not relevant to available documents',
                    },
                },
            })

            await useChat.getState().sendMessage('Unrelated question')

            expect(toast.error).toHaveBeenCalledWith('Relevance Check Failed', {
                description: 'Query not relevant to available documents. Try a different question.',
            })
        })

        it('handles unknown guardrail type (422)', async () => {
            ;(api.post as any).mockRejectedValue({
                response: {
                    status: 422,
                    data: {
                        error: 'guardrail_blocked',
                        guardrail_type: 'toxicity',
                        message: 'Content blocked by safety filter',
                    },
                },
            })

            await useChat.getState().sendMessage('Bad question')

            expect(toast.error).toHaveBeenCalledWith('Response Blocked', {
                description: 'Content blocked by safety filter',
            })
        })

        it('handles generic (non-guardrail) errors', async () => {
            ;(api.post as any).mockRejectedValue({
                response: { status: 500 },
            })

            await useChat.getState().sendMessage('Test')

            expect(toast.error).toHaveBeenCalledWith('Failed to send message')
            expect(useChat.getState().error).toBe('Failed to send message')
            expect(useChat.getState().isStreaming).toBe(false)
        })

        it('preserves user message after guardrail error', async () => {
            ;(api.post as any).mockRejectedValue({
                response: {
                    status: 422,
                    data: {
                        error: 'guardrail_blocked',
                        guardrail_type: 'hallucination',
                        message: 'Blocked',
                    },
                },
            })

            await useChat.getState().sendMessage('My question')

            const msgs = useChat.getState().messages
            expect(msgs[0].role).toBe('user')
            expect(msgs[0].content).toBe('My question')
            expect(msgs[1].role).toBe('system')
        })
    })

    // =====================
    // sendMessage — auto-create session
    // =====================

    describe('sendMessage — auto-create session', () => {
        it('creates session automatically when no currentSessionId', async () => {
            const mockSession = { id: 'auto-sess', title: 'Hello...' }
            const mockResponse = { id: 'ai-1', role: 'assistant', content: 'Hi there' }
            ;(api.post as any)
                .mockResolvedValueOnce({ data: mockSession })
                .mockResolvedValueOnce({ data: mockResponse })

            await useChat.getState().sendMessage('Hello world')

            // First call: createSession
            expect((api.post as any).mock.calls[0][0]).toBe('/chat/sessions')
            // Second call: sendMessage to the new session
            expect((api.post as any).mock.calls[1][0]).toBe('/chat/sessions/auto-sess/messages')
        })

        it('fails gracefully when session creation fails', async () => {
            ;(api.post as any).mockRejectedValue(new Error('Session creation failed'))

            await useChat.getState().sendMessage('Hello')

            expect(useChat.getState().isStreaming).toBe(false)
            // User message is still added (optimistic)
            expect(useChat.getState().messages[0].role).toBe('user')
        })
    })

    // =====================
    // setCurrentSession
    // =====================

    describe('setCurrentSession', () => {
        it('sets currentSessionId and loads session messages', async () => {
            ;(api.get as any).mockResolvedValue({
                data: { items: [{ id: 'm1', role: 'user', content: 'Hi' }] }
            })

            useChat.getState().setCurrentSession('sess-xyz')

            expect(useChat.getState().currentSessionId).toBe('sess-xyz')
            // loadSession is called (async)
            await vi.waitFor(() => {
                expect(api.get).toHaveBeenCalledWith('/chat/sessions/sess-xyz/messages')
            })
        })
    })
})
