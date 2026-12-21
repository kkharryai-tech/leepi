/**
 * Chat orchestration hook — shared logic between landing page and /chat.
 *
 * Extracted from ChatPageContent to enable reuse across different layouts.
 * Manages WebSocket lifecycle, session routing, message sending, attachments,
 * and local UI state (input, modals).
 *
 * ## Performance: Zustand Selector Strategy
 *
 * This hook uses **granular Zustand selectors** to minimize re-renders during
 * WebSocket streaming. Without selectors, every token arrival (~50/sec) would
 * re-render all consumers of this hook because the entire store is subscribed.
 *
 * Strategy:
 * - **Actions** (functions): Selected individually via `useChat(s => s.fn)`.
 *   Zustand action references are stable — they never change, so selecting
 *   them individually causes zero re-renders.
 * - **Streaming state** (messages, isStreaming, streamingMessageId): Grouped
 *   with `useShallow` — only re-renders when these specific values change.
 * - **Session state** (sessions, currentSessionId, isLoading): Separate
 *   `useShallow` group — changes infrequently (session switch only).
 * - **User preferences** (selectedDocumentIds, webSearchEnabled, etc.):
 *   Separate `useShallow` group — changes only on manual user action.
 *
 * @see https://docs.pmnd.rs/zustand/guides/prevent-rerenders-with-use-shallow
 */

import { useState, useEffect, useCallback, useMemo } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { useChat } from '@/stores/chat-store'
import { useDocuments } from '@/stores/documents-store'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { useChatSessionsQuery } from '@/hooks/queries/use-chat'
import { useAuth } from '@/stores/auth-store'
import { useFileAttachment } from '@/hooks/use-file-attachment'
import { useChatWebSocket } from '@/hooks/use-chat-websocket'
import { fetchConfidenceConfig } from '@/config/chat-confidence'
import type { Message, Session } from '@/types/chat'

interface UseChatOrchestrationOptions {
    /** Session ID to load (from URL param or route param) */
    sessionId?: string
    /** Initial query to pre-fill input (from ?q= search param) */
    initialQuery?: string
    /** Callback when session changes — consumer handles URL updates */
    onSessionChange?: (sessionId: string | null) => void
}

interface AttachmentInputProps {
    attachments: any[]
    onFilesSelected: (files: File[]) => void
    onUrlSubmitted: (url: string) => void
    onRemoveAttachment: (id: string) => void
    onOpenDocSelector: () => void
    urlLoading?: boolean
    librarySourceCount?: number
    selectedSourceCount?: number
    webSearchEnabled?: boolean
    onToggleWebSearch?: () => void
}

interface UseChatOrchestrationReturn {
    // Store state
    messages: Message[]
    sessions: Session[]
    currentSessionId: string | null
    isStreaming: boolean
    isLoading: boolean
    selectedDocumentIds: string[]
    webSearchEnabled: boolean
    streamingMessageId: string | null
    documents: any[]
    wsIsConnected: boolean
    wsIsReconnecting: boolean
    isEmpty: boolean

    // Local state
    inputValue: string
    setInputValue: (v: string) => void
    docSelectorOpen: boolean
    setDocSelectorOpen: (v: boolean) => void

    // Actions
    handleSend: (content: string) => Promise<void>
    handleSelectSession: (sessionId: string) => void
    handleNewChat: () => void
    handleSuggestionClick: (prompt: string) => void
    setSelectedDocumentIds: (ids: string[]) => void
    setWebSearchEnabled: (enabled: boolean) => void
    // Attachment
    attachments: any[]
    attachedDocumentIds: string[]
    attachmentInputProps: AttachmentInputProps
    addFiles: (files: File[]) => void

}

export function useChatOrchestration({
    sessionId,
    initialQuery,
    onSessionChange,
}: UseChatOrchestrationOptions): UseChatOrchestrationReturn {
    const { user } = useAuth()

    // =========================================================================
    // Chat store — granular selectors to prevent re-render cascades
    // =========================================================================

    // --- Actions (stable references, never trigger re-renders) ---
    const sendMessage = useChat(s => s.sendMessage)
    const setSelectedDocumentIds = useChat(s => s.setSelectedDocumentIds)
    const setCurrentSession = useChat(s => s.setCurrentSession)
    const clearCurrentSession = useChat(s => s.clearCurrentSession)
    const setWebSearchEnabled = useChat(s => s.setWebSearchEnabled)
    const setWsConnected = useChat(s => s.setWsConnected)

    // --- WS callbacks (stable references, used in wsCallbacks memo below) ---
    const onWsStart = useChat(s => s.onWsStart)
    const onWsToken = useChat(s => s.onWsToken)
    const onWsDone = useChat(s => s.onWsDone)
    const onWsSources = useChat(s => s.onWsSources)
    const onWsSections = useChat(s => s.onWsSections)
    const onWsError = useChat(s => s.onWsError)

    // --- Streaming state (changes on every token — isolated to minimize blast radius) ---
    const { messages, isStreaming, streamingMessageId } = useChat(
        useShallow(s => ({
            messages: s.messages,
            isStreaming: s.isStreaming,
            streamingMessageId: s.streamingMessageId,
        }))
    )

    // --- Session state (changes only on session switch — infrequent) ---
    const { currentSessionId, isLoading } = useChat(
        useShallow(s => ({
            currentSessionId: s.currentSessionId,
            isLoading: s.isLoading,
        }))
    )

    // --- Sessions list (TanStack Query — auto-fetched, no manual loadSessions needed) ---
    const { data: sessions = [] } = useChatSessionsQuery()

    // --- User preference state (changes only on manual toggle) ---
    const { selectedDocumentIds, webSearchEnabled } = useChat(
        useShallow(s => ({
            selectedDocumentIds: s.selectedDocumentIds,
            webSearchEnabled: s.webSearchEnabled,
        }))
    )

    // Reload current session messages from REST after WS reconnect
    const handleWsReconnect = useCallback(() => {
        const sid = useChat.getState().currentSessionId
        if (sid) {
            useChat.getState().loadSession(sid)
        }
    }, [])

    // Stable callback object for WS hook — avoids reconnection on every render
    const wsCallbacks = useMemo(() => ({
        onStart: onWsStart,
        onToken: onWsToken,
        onDone: onWsDone,
        onSources: onWsSources,
        onSections: onWsSections,
        onError: onWsError,
        onReconnect: handleWsReconnect,
    }), [onWsStart, onWsToken, onWsDone, onWsSources, onWsSections, onWsError, handleWsReconnect])

    const {
        connect: wsConnect,
        disconnect: wsDisconnect,
        subscribe: wsSubscribe,
        sendMessage: wsSendMessage,
        isConnected: wsIsConnected,
        isReconnecting: wsIsReconnecting,
    } = useChatWebSocket(wsCallbacks)

    // Sync WS connection state to store
    useEffect(() => {
        setWsConnected(wsIsConnected)
    }, [wsIsConnected, setWsConnected])

    // Fetch confidence thresholds from backend (cached after first call)
    useEffect(() => {
        fetchConfidenceConfig()
    }, [])

    // Connect WS on mount when user is available
    useEffect(() => {
        if (user?.id) {
            wsConnect(user.id)
        }
        return () => {
            wsDisconnect()
        }
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [user?.id])

    // Subscribe to session when it changes
    useEffect(() => {
        if (currentSessionId && wsIsConnected) {
            wsSubscribe(currentSessionId)
        }
    }, [currentSessionId, wsIsConnected, wsSubscribe])

    // --- Documents (TanStack Query for server state, Zustand for client state) ---
    const { data: documents = [] } = useDocumentsQuery()
    const urlIngesting = useDocuments(s => s.urlIngesting)

    const {
        attachments,
        addFiles,
        addUrl,
        removeAttachment,
        clearAttachments,
        attachedDocumentIds,
    } = useFileAttachment()

    // Local state
    const [inputValue, setInputValue] = useState(initialQuery || '')
    const [docSelectorOpen, setDocSelectorOpen] = useState(false)
    // Sessions auto-fetched by TanStack Query (useChatSessionsQuery above).

    // Handle session routing from options
    useEffect(() => {
        if (sessionId && sessionId !== currentSessionId) {
            setCurrentSession(sessionId)
        }
    }, [sessionId, currentSessionId, setCurrentSession])

    // Handle initial query (only on mount)
    useEffect(() => {
        if (initialQuery) {
            setInputValue(initialQuery)
        }
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [])

    // Auto-select newly attached documents for RAG scoping.
    // Uses getState() to read latest selectedDocumentIds without subscribing (avoids loop).
    useEffect(() => {
        if (attachedDocumentIds.length === 0) return
        const currentSelected = useChat.getState().selectedDocumentIds
        const currentSet = new Set(currentSelected)
        const newIds = attachedDocumentIds.filter(id => !currentSet.has(id))
        if (newIds.length > 0) {
            setSelectedDocumentIds([...currentSelected, ...newIds])
        }
    }, [attachedDocumentIds, setSelectedDocumentIds])

    // Auto-select all documents for fresh chat sessions (no messages yet).
    // Users prefer starting with all sources selected rather than empty.
    useEffect(() => {
        if (documents.length === 0) return
        if (messages.length > 0) return
        const currentSelected = useChat.getState().selectedDocumentIds
        if (currentSelected.length > 0) return
        const completedIds = documents
            .filter((d: any) => d.status === 'completed')
            .map((d: any) => d.id)
        if (completedIds.length > 0) {
            setSelectedDocumentIds(completedIds)
        }
    }, [documents, messages.length, setSelectedDocumentIds])

    const handleSend = useCallback(async (content: string) => {
        // Merge inline attachments with panel-selected document IDs for RAG scoping
        const mergedDocIds = [...new Set([...selectedDocumentIds, ...attachedDocumentIds])]
        if (mergedDocIds.length > 0 && mergedDocIds.length !== selectedDocumentIds.length) {
            setSelectedDocumentIds(mergedDocIds)
        }
        // Optimistic clear — input clears immediately so user can type during streaming
        setInputValue('')
        clearAttachments()
        try {
            await sendMessage(content, wsSendMessage)
        } catch {
            // Restore input on failure so user can retry
            setInputValue(content)
        }
    }, [sendMessage, wsSendMessage, selectedDocumentIds, attachedDocumentIds, setSelectedDocumentIds, clearAttachments])

    const handleSuggestionClick = useCallback((prompt: string) => {
        setInputValue(prompt)
    }, [])

    const handleSelectSession = useCallback((sid: string) => {
        setCurrentSession(sid)
        onSessionChange?.(sid)
    }, [setCurrentSession, onSessionChange])

    const handleNewChat = useCallback(() => {
        clearCurrentSession()
        onSessionChange?.(null)
    }, [clearCurrentSession, onSessionChange])

    const isEmpty = messages.length === 0

    // Attachment props for ChatInput — memoized to prevent re-renders
    const attachmentInputProps = useMemo<AttachmentInputProps>(() => ({
        attachments,
        onFilesSelected: addFiles,
        onUrlSubmitted: addUrl,
        onRemoveAttachment: removeAttachment,
        onOpenDocSelector: () => setDocSelectorOpen(true),
        urlLoading: urlIngesting,
        librarySourceCount: documents.length,
        selectedSourceCount: new Set([...selectedDocumentIds, ...attachedDocumentIds]).size,
        webSearchEnabled,
        onToggleWebSearch: () => setWebSearchEnabled(!webSearchEnabled),
    }), [attachments, addFiles, addUrl, removeAttachment, urlIngesting,
         documents.length, selectedDocumentIds, attachedDocumentIds, webSearchEnabled, setWebSearchEnabled])

    return {
        messages,
        sessions,
        currentSessionId,
        isStreaming,
        isLoading,
        selectedDocumentIds,
        webSearchEnabled,
        streamingMessageId,
        documents,
        wsIsConnected,
        wsIsReconnecting,
        isEmpty,
        inputValue,
        setInputValue,
        docSelectorOpen,
        setDocSelectorOpen,
        handleSend,
        handleSelectSession,
        handleNewChat,
        handleSuggestionClick,
        setSelectedDocumentIds,
        setWebSearchEnabled,
        attachments,
        attachedDocumentIds,
        attachmentInputProps,
        addFiles,
    }
}
