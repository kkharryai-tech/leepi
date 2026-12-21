/**
 * Tests for useChatOrchestration hook — extracted chat orchestration logic.
 *
 * TDD: These tests define the expected behavior BEFORE implementation.
 */

import { renderHook, act } from '@testing-library/react'

// Mock all dependencies before importing the hook
const mockSendMessage = vi.fn()
const mockSetCurrentSession = vi.fn()
const mockClearCurrentSession = vi.fn()
const mockSetSelectedDocumentIds = vi.fn()
const mockSetWebSearchEnabled = vi.fn()
const mockSetWsConnected = vi.fn()
const mockOnWsStart = vi.fn()
const mockOnWsToken = vi.fn()
const mockOnWsDone = vi.fn()
const mockOnWsSources = vi.fn()
const mockOnWsError = vi.fn()

// Selector-aware store mock: when called with a selector fn (e.g.
// `useChat(s => s.sendMessage)`), applies selector to the mock state.
// When called without a selector, returns the full state object.
const mockChatState = {
    messages: [],
    sendMessage: mockSendMessage,
    isStreaming: false,
    isLoading: false,
    sessions: [],
    currentSessionId: null,
    selectedDocumentIds: [],
    setSelectedDocumentIds: mockSetSelectedDocumentIds,
    setCurrentSession: mockSetCurrentSession,
    clearCurrentSession: mockClearCurrentSession,
    webSearchEnabled: false,
    setWebSearchEnabled: mockSetWebSearchEnabled,
    setWsConnected: mockSetWsConnected,
    onWsStart: mockOnWsStart,
    onWsToken: mockOnWsToken,
    onWsDone: mockOnWsDone,
    onWsSources: mockOnWsSources,
    onWsError: mockOnWsError,
    streamingMessageId: null,
}

vi.mock('@/stores/chat-store', () => ({
    useChat: vi.fn((selector?: (s: any) => any) => selector ? selector(mockChatState) : mockChatState),
}))

// Sessions query (auto-fetched by TanStack Query)
vi.mock('@/hooks/queries/use-chat', () => ({
    useChatSessionsQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

// Documents: TanStack Query for server state, Zustand for client-only state
vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

const mockDocumentsState = {
    urlIngesting: false,
}

vi.mock('@/stores/documents-store', () => ({
    useDocuments: vi.fn((selector?: (s: any) => any) => selector ? selector(mockDocumentsState) : mockDocumentsState),
}))

vi.mock('@/stores/auth-store', () => ({
    useAuth: vi.fn(() => ({
        user: { id: 'user-1', name: 'Test User' },
        isAuthenticated: true,
    })),
}))

const mockWsConnect = vi.fn()
const mockWsDisconnect = vi.fn()
const mockWsSubscribe = vi.fn()
const mockWsSendMessage = vi.fn()

vi.mock('@/hooks/use-chat-websocket', () => ({
    useChatWebSocket: vi.fn(() => ({
        connect: mockWsConnect,
        disconnect: mockWsDisconnect,
        subscribe: mockWsSubscribe,
        sendMessage: mockWsSendMessage,
        isConnected: false,
    })),
}))

const mockAddFiles = vi.fn()
const mockAddUrl = vi.fn()
const mockRemoveAttachment = vi.fn()
const mockClearAttachments = vi.fn()

vi.mock('@/hooks/use-file-attachment', () => ({
    useFileAttachment: vi.fn(() => ({
        attachments: [],
        addFiles: mockAddFiles,
        addUrl: mockAddUrl,
        removeAttachment: mockRemoveAttachment,
        clearAttachments: mockClearAttachments,
        attachedDocumentIds: [],
    })),
}))

// Connectors query mock (auto-fetched by TanStack Query)
vi.mock('@/hooks/queries/use-connectors', () => ({
    useConnectorProvidersQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

// Chat confidence config mock
vi.mock('@/config/chat-confidence', () => ({
    fetchConfidenceConfig: vi.fn(),
}))

import { useChatOrchestration } from '../use-chat-orchestration'

describe('useChatOrchestration', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('returns empty messages when no session is active', () => {
        const { result } = renderHook(() => useChatOrchestration({}))
        expect(result.current.messages).toEqual([])
        expect(result.current.isEmpty).toBe(true)
    })

    it('sessions are auto-fetched via TanStack Query (no manual loadSessions)', () => {
        const { result } = renderHook(() => useChatOrchestration({}))
        // Sessions auto-load via useChatSessionsQuery — no manual fetch call needed
        expect(result.current.sessions).toEqual([])
    })

    it('documents are auto-fetched via TanStack Query (no manual fetchDocuments)', () => {
        const { result } = renderHook(() => useChatOrchestration({}))
        // Documents auto-load via useDocumentsQuery — no manual fetch call needed
        expect(result.current.documents).toEqual([])
    })

    it('calls wsConnect with user id on mount', () => {
        renderHook(() => useChatOrchestration({}))
        expect(mockWsConnect).toHaveBeenCalledWith('user-1')
    })

    it('calls wsDisconnect on unmount', () => {
        const { unmount } = renderHook(() => useChatOrchestration({}))
        unmount()
        expect(mockWsDisconnect).toHaveBeenCalled()
    })

    it('sets inputValue from initialQuery option', () => {
        const { result } = renderHook(() =>
            useChatOrchestration({ initialQuery: 'test query' })
        )
        expect(result.current.inputValue).toBe('test query')
    })

    it('calls setCurrentSession when sessionId option is provided', () => {
        renderHook(() => useChatOrchestration({ sessionId: 'session-123' }))
        expect(mockSetCurrentSession).toHaveBeenCalledWith('session-123')
    })

    it('handleSend clears input immediately before sendMessage resolves', async () => {
        // Use a deferred promise to verify input clears before sendMessage completes
        let resolveSend!: () => void
        mockSendMessage.mockImplementation(() => new Promise<void>(r => { resolveSend = r }))

        const { result } = renderHook(() => useChatOrchestration({}))

        await act(async () => {
            result.current.setInputValue('hello')
        })

        // Start send — don't await yet
        let sendPromise: Promise<void>
        act(() => {
            sendPromise = result.current.handleSend('hello')
        })

        // Input should already be cleared before sendMessage resolves
        expect(result.current.inputValue).toBe('')
        expect(mockClearAttachments).toHaveBeenCalled()

        // Now resolve sendMessage
        await act(async () => {
            resolveSend()
            await sendPromise!
        })

        expect(mockSendMessage).toHaveBeenCalledWith('hello', mockWsSendMessage)
        expect(result.current.inputValue).toBe('')
    })

    it('handleSend restores input on sendMessage failure', async () => {
        mockSendMessage.mockRejectedValue(new Error('Network error'))

        const { result } = renderHook(() => useChatOrchestration({}))

        await act(async () => {
            result.current.setInputValue('hello')
        })

        await act(async () => {
            await result.current.handleSend('hello')
        })

        // Input should be restored on failure
        expect(result.current.inputValue).toBe('hello')
    })

    it('handleNewChat clears session and calls onSessionChange', () => {
        const onSessionChange = vi.fn()
        const { result } = renderHook(() =>
            useChatOrchestration({ onSessionChange })
        )

        act(() => {
            result.current.handleNewChat()
        })

        expect(mockClearCurrentSession).toHaveBeenCalled()
        expect(onSessionChange).toHaveBeenCalledWith(null)
    })

    it('handleSelectSession sets session and calls onSessionChange', () => {
        const onSessionChange = vi.fn()
        const { result } = renderHook(() =>
            useChatOrchestration({ onSessionChange })
        )

        act(() => {
            result.current.handleSelectSession('session-456')
        })

        expect(mockSetCurrentSession).toHaveBeenCalledWith('session-456')
        expect(onSessionChange).toHaveBeenCalledWith('session-456')
    })

    it('handleSuggestionClick sets inputValue', () => {
        const { result } = renderHook(() => useChatOrchestration({}))

        act(() => {
            result.current.handleSuggestionClick('summarize my docs')
        })

        expect(result.current.inputValue).toBe('summarize my docs')
    })

    it('provides attachmentInputProps with correct callbacks', () => {
        const { result } = renderHook(() => useChatOrchestration({}))

        expect(result.current.attachmentInputProps).toBeDefined()
        expect(result.current.attachmentInputProps.onFilesSelected).toBe(mockAddFiles)
        expect(result.current.attachmentInputProps.onUrlSubmitted).toBe(mockAddUrl)
        expect(result.current.attachmentInputProps.onRemoveAttachment).toBe(mockRemoveAttachment)
    })

    it('exposes modal state setters', () => {
        const { result } = renderHook(() => useChatOrchestration({}))

        act(() => {
            result.current.setDocSelectorOpen(true)
        })
        expect(result.current.docSelectorOpen).toBe(true)
    })
})
