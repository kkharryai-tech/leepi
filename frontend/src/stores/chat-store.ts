import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { ChatState, Message, Session } from '@/types/chat'
import { SourceAttribution } from '@/types/citations'
import api from '@/lib/api'
import { toast } from 'sonner'
import { trackEvent } from '@/lib/analytics'
import { getQueryClient } from '@/lib/query-client'
import { queryKeys } from '@/lib/query-keys'

interface ChatActions {
    createSession: (title?: string) => Promise<Session | null>
    loadSession: (sessionId: string) => Promise<void>
    sendMessage: (content: string, wsSendFn?: (payload: WsSendPayload) => boolean) => Promise<void>
    sendMessageViaRest: (content: string) => Promise<void>
    clearCurrentSession: () => void
    setCurrentSession: (sessionId: string) => void
    setSelectedDocumentIds: (ids: string[]) => void
    setWebSearchEnabled: (enabled: boolean) => void
    clearAll: () => void
    setWsConnected: (connected: boolean) => void
    onWsStart: (payload: { messageId: string; sessionId: string }) => void
    onWsToken: (payload: { token: string; messageId: string }) => void
    onWsDone: (payload: { messageId: string; totalTokens?: number }) => void
    onWsSources: (payload: { messageId: string; citations: any[] }) => void
    onWsSections: (payload: { message_id: string; sections: any[] }) => void
    onWsError: (payload: { message: string; code?: string }) => void
}

export interface WsSendPayload {
    sessionId: string
    content: string
    documentIds?: string[]
    webSearchEnabled?: boolean
}

interface WsStreamState {
    wsConnected: boolean
    streamingMessageId: string | null
}

/** Map backend message (with citations) to frontend Message (with sources) */
function mapApiMessage(msg: any): Message {
    return {
        id: msg.id,
        role: msg.role,
        content: msg.content,
        createdAt: msg.createdAt || msg.created_at,
        confidenceScore: msg.confidenceScore,
        suggestedQuestions: msg.suggestedQuestions || msg.suggested_questions || [],
        tokensUsed: msg.tokensUsed,
        feedbackRating: msg.feedbackRating ?? msg.feedback_rating ?? null,
        metadataJson: msg.metadataJson,
        sources: msg.citations?.length > 0
            ? msg.citations.map((c: any) => ({
                type: (c.type || 'document') as 'document' | 'web',
                title: c.documentTitle || c.title || 'Unknown Source',
                snippet: c.text || c.snippet,
                relevanceScore: c.relevanceScore,
                documentId: c.documentId,
                pageNumber: c.pageNumber,
                url: c.type === 'web'
                    ? c.url
                    : (c.documentId ? `/documents/${c.documentId}` : undefined),
            }))
            : undefined,
        structuredSections: msg.structuredSections || msg.structured_sections || undefined,
    }
}

/** Map raw citation objects from WS sources to SourceAttribution[] */
function mapCitations(citations: any[]): SourceAttribution[] {
    return citations.map((c: any) => ({
        type: (c.type || 'document') as 'document' | 'web',
        title: c.document_title || c.documentTitle || c.title || 'Unknown Source',
        snippet: c.text || c.snippet,
        relevanceScore: c.relevance_score || c.relevanceScore,
        documentId: c.document_id || c.documentId,
        pageNumber: c.page_number || c.pageNumber,
        url: c.type === 'web'
            ? c.url
            : (c.document_id || c.documentId ? `/documents/${c.document_id || c.documentId}` : undefined),
    }))
}

export const useChat = create<ChatState & ChatActions & WsStreamState>()(
    persist(
        (set, get) => ({
            sessions: [],
            currentSessionId: null,
            messages: [],
            isStreaming: false,
            isLoading: false,
            error: null,
            selectedDocumentIds: [],
            webSearchEnabled: false,
            wsConnected: false,
            streamingMessageId: null,

            createSession: async (title) => {
                try {
                    set({ isLoading: true, error: null })
                    const response = await api.post('/chat/sessions', { title })
                    const newSession = response.data
                    set({
                        currentSessionId: newSession.id,
                        isLoading: false
                    })
                    // Invalidate sessions query so TanStack Query picks up the new session
                    getQueryClient().invalidateQueries({ queryKey: queryKeys.chat.sessions() })
                    trackEvent('chat_session_created', { title: newSession.title || '' })
                    return newSession
                } catch (error) {
                    console.error('Failed to create session:', error)
                    set({ error: 'Failed to create session', isLoading: false })
                    toast.error('Failed to create new chat session')
                    return null
                }
            },

            loadSession: async (sessionId) => {
                try {
                    set({ isLoading: true, error: null, currentSessionId: sessionId })
                    const response = await api.get(`/chat/sessions/${sessionId}/messages`)
                    const mapped = (response.data.items || []).map(mapApiMessage)
                    set({ messages: mapped, isLoading: false })
                } catch (error) {
                    console.error('Failed to load messages:', error)
                    set({ error: 'Failed to load messages', isLoading: false })
                    toast.error('Failed to load chat history')
                }
            },

            setSelectedDocumentIds: (ids) => {
                set({ selectedDocumentIds: ids })
            },

            setWebSearchEnabled: (enabled) => {
                set({ webSearchEnabled: enabled })
            },

            /**
             * Primary send — delegates to WebSocket when connected, REST fallback otherwise.
             *
             * @param content - User message text
             * @param wsSendFn - Optional WS send function from the hook. When provided
             *   and WS is connected, the message is sent via WebSocket for streaming.
             */
            sendMessage: async (content, wsSendFn) => {
                if (!content.trim()) return
                if (get().isStreaming) {
                    toast.warning('Please wait for the current response to finish.')
                    return
                }

                const { wsConnected, currentSessionId, messages, selectedDocumentIds, webSearchEnabled } = get()

                trackEvent('chat_message_sent', {
                    hasDocuments: selectedDocumentIds.length > 0,
                    documentCount: selectedDocumentIds.length,
                    webSearch: webSearchEnabled,
                })

                // WebSocket path
                if (wsConnected && wsSendFn) {
                    const userMessage: Message = {
                        id: `user-${Date.now()}`,
                        role: 'user',
                        content,
                        createdAt: new Date().toISOString()
                    }

                    set({
                        messages: [...messages, userMessage],
                        isStreaming: true,
                        error: null,
                    })

                    let sessionId = currentSessionId
                    if (!sessionId) {
                        const session = await get().createSession(content.slice(0, 30))
                        if (!session) {
                            set({ isStreaming: false, error: 'Failed to create session' })
                            toast.error('Failed to create chat session')
                            return
                        }
                        sessionId = session.id
                    }

                    const sent = wsSendFn({
                        sessionId,
                        content,
                        documentIds: selectedDocumentIds.length > 0 ? selectedDocumentIds : undefined,
                        webSearchEnabled: webSearchEnabled || undefined,
                    })

                    if (!sent) {
                        // WS send failed — fall back to REST
                        set({ isStreaming: false })
                        await get().sendMessageViaRest(content)
                    }
                    return
                }

                // REST fallback
                await get().sendMessageViaRest(content)
            },

            /**
             * REST fallback — blocking POST, waits for full response.
             */
            sendMessageViaRest: async (content) => {
                const { currentSessionId, messages, selectedDocumentIds, webSearchEnabled } = get()

                if (!content.trim()) return

                const userMessage: Message = {
                    id: Date.now().toString(),
                    role: 'user',
                    content,
                    createdAt: new Date().toISOString()
                }

                set({
                    messages: [...messages, userMessage],
                    isStreaming: true
                })

                try {
                    let sessionId = currentSessionId
                    if (!sessionId) {
                        const session = await get().createSession(content.slice(0, 30))
                        if (!session) throw new Error('Failed to create session')
                        sessionId = session.id
                    }

                    const response = await api.post(`/chat/sessions/${sessionId}/messages`, {
                        content,
                        stream: false,
                        ...(selectedDocumentIds.length > 0 && { documentIds: selectedDocumentIds }),
                        ...(webSearchEnabled && { webSearchEnabled: true }),
                    }, { timeout: 60000 })

                    const data = response.data
                    const aiMessage = mapApiMessage(data)

                    set((state) => ({
                        messages: [...state.messages, aiMessage],
                        isStreaming: false
                    }))
                } catch (error: any) {
                    console.error('Failed to send message:', error)

                    if (error.response?.status === 422 && error.response?.data?.error === 'guardrail_blocked') {
                        const guardrailType = error.response.data.guardrail_type || 'unknown'
                        const message = error.response.data.message || 'Response blocked by quality filter'

                        if (guardrailType === 'hallucination') {
                            toast.error('Response Quality Check', {
                                description: 'Not enough citations in context. Try refining your query or being more specific.'
                            })
                        } else if (guardrailType === 'relevance') {
                            toast.error('Relevance Check Failed', {
                                description: 'Query not relevant to available documents. Try a different question.'
                            })
                        } else {
                            toast.error('Response Blocked', {
                                description: message
                            })
                        }

                        const systemMessage: Message = {
                            id: `system-${Date.now()}`,
                            role: 'system',
                            content: `⚠️ Response blocked: ${message}\n\nTip: Try asking a more specific question or refining your search terms.`,
                            createdAt: new Date().toISOString()
                        }

                        set((state) => ({
                            messages: [...state.messages, systemMessage],
                            error: message,
                            isStreaming: false
                        }))
                    } else {
                        set({ error: 'Failed to send message', isStreaming: false })
                        toast.error('Failed to send message')
                    }
                }
            },

            setWsConnected: (connected) => {
                const wasConnected = get().wsConnected
                set({ wsConnected: connected })
                // WS disconnected while streaming — clear stuck state
                if (wasConnected && !connected && get().isStreaming) {
                    set({ isStreaming: false, streamingMessageId: null })
                    toast.warning('Connection lost during response. Message may be incomplete.')
                }
            },

            /** WS callback: streaming started — create placeholder assistant message */
            onWsStart: (payload) => {
                const assistantMessage: Message = {
                    id: payload.messageId,
                    role: 'assistant',
                    content: '',
                    createdAt: new Date().toISOString(),
                }

                set((state) => ({
                    messages: [...state.messages, assistantMessage],
                    streamingMessageId: payload.messageId,
                    isStreaming: true,
                }))
            },

            /** WS callback: append token to streaming message */
            onWsToken: (payload) => {
                if (payload.messageId !== get().streamingMessageId) return
                set((state) => ({
                    messages: state.messages.map(m =>
                        m.id === payload.messageId
                            ? { ...m, content: m.content + payload.token }
                            : m
                    ),
                }))
            },

            /** WS callback: streaming complete */
            onWsDone: (payload) => {
                if (get().streamingMessageId && payload.messageId !== get().streamingMessageId) return
                const msg = get().messages.find(m => m.id === payload.messageId)
                trackEvent('chat_response_received', {
                    responseLength: msg?.content.length || 0,
                    totalTokens: payload.totalTokens || 0,
                })
                set({
                    streamingMessageId: null,
                    isStreaming: false,
                })
            },

            /** WS callback: citations received — attach to message */
            onWsSources: (payload) => {
                const sources = mapCitations(payload.citations)
                set((state) => ({
                    messages: state.messages.map(m =>
                        m.id === payload.messageId
                            ? { ...m, sources }
                            : m
                    ),
                }))
            },

            /** WS callback: SmartCard sections received — attach to message */
            onWsSections: (payload) => {
                set((state) => ({
                    messages: state.messages.map(m =>
                        m.id === payload.message_id
                            ? { ...m, structuredSections: payload.sections }
                            : m
                    ),
                }))
            },

            /** WS callback: error during streaming */
            onWsError: (payload) => {
                set({
                    isStreaming: false,
                    streamingMessageId: null,
                    error: payload.message,
                })
                toast.error('Streaming error', { description: payload.message })
            },

            clearCurrentSession: () => {
                set({ currentSessionId: null, messages: [], streamingMessageId: null })
            },

            clearAll: () => {
                set({
                    sessions: [],
                    currentSessionId: null,
                    messages: [],
                    isStreaming: false,
                    isLoading: false,
                    error: null,
                    selectedDocumentIds: [],
                    webSearchEnabled: false,
                    wsConnected: false,
                    streamingMessageId: null,
                })
                // Clear cached sessions in TanStack Query
                getQueryClient().invalidateQueries({ queryKey: queryKeys.chat.sessions() })
            },

            setCurrentSession: (sessionId) => {
                set({ currentSessionId: sessionId })
                get().loadSession(sessionId)
            }
        }),
        {
            name: 'chat-storage',
            partialize: (state) => ({ webSearchEnabled: state.webSearchEnabled }),
        }
    )
)
