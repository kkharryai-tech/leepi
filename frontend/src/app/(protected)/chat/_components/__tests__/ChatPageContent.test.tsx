/**
 * Integration tests for ChatPageContent — attachment wiring.
 *
 * Verifies that inline attachments merge with panel-selected document IDs
 * for RAG scoping, and that attachments clear after message send.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ChatPageContent } from '../ChatPageContent'

// --- Mocks for all external dependencies ---

const mockPush = vi.fn()
const mockParams: Record<string, string> = {}
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
    useParams: () => mockParams,
    useSearchParams: () => ({
        get: vi.fn().mockReturnValue(null),
    }),
}))

// Chat store mock — supports both selector and no-selector access patterns.
// When called with a selector fn (e.g. `useChat(s => s.sendMessage)`), the
// selector is applied to the mock state. When called without a selector
// (legacy pattern), the full state object is returned.
const mockSendMessage = vi.fn().mockResolvedValue(undefined)
const mockSetSelectedDocumentIds = vi.fn()
const mockClearCurrentSession = vi.fn()
const mockSetCurrentSession = vi.fn()
const mockSetWebSearchEnabled = vi.fn()
const mockSetWsConnected = vi.fn()

const mockChatState = {
    messages: [],
    sendMessage: mockSendMessage,
    isStreaming: false,
    isLoading: false,
    sessions: [],
    currentSessionId: null,
    selectedDocumentIds: ['existing-doc-1'],
    setSelectedDocumentIds: mockSetSelectedDocumentIds,
    setCurrentSession: mockSetCurrentSession,
    clearCurrentSession: mockClearCurrentSession,
    webSearchEnabled: false,
    setWebSearchEnabled: mockSetWebSearchEnabled,
    setWsConnected: mockSetWsConnected,
    onWsStart: vi.fn(),
    onWsToken: vi.fn(),
    onWsDone: vi.fn(),
    onWsSources: vi.fn(),
    onWsError: vi.fn(),
    streamingMessageId: null,
}

vi.mock('@/stores/chat-store', () => {
    // Build mock with both hook call and getState() support.
    // References to mockChatState are inside functions (lazy) so hoisting is safe.
    const hook: any = (selector?: (s: any) => any) => selector ? selector(mockChatState) : mockChatState
    hook.getState = () => mockChatState
    return { useChat: hook }
})

// Chat queries (auto-fetched by TanStack Query)
vi.mock('@/hooks/queries/use-chat', () => ({
    useChatSessionsQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

// Chat mutations
vi.mock('@/hooks/mutations/use-chat-mutations', () => ({
    useSubmitFeedback: vi.fn(() => ({
        mutateAsync: vi.fn(),
        isPending: false,
    })),
}))

// Documents: TanStack Query for server state, Zustand for client-only state
vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: () => ({ data: [], isLoading: false }),
}))

const mockDocumentsState = {
    urlIngesting: false,
}

vi.mock('@/stores/documents-store', () => ({
    useDocuments: (selector?: (s: any) => any) => selector ? selector(mockDocumentsState) : mockDocumentsState,
}))

// Connectors query mock (used by useChatOrchestration)
vi.mock('@/hooks/queries/use-connectors', () => ({
    useConnectorProvidersQuery: vi.fn(() => ({ data: [], isLoading: false })),
}))

// Chat confidence config mock
vi.mock('@/config/chat-confidence', () => ({
    fetchConfidenceConfig: vi.fn(),
}))

// Auth store mock
vi.mock('@/stores/auth-store', () => ({
    useAuth: () => ({
        user: { id: 'user-1', name: 'Test User', email: 'test@leepi.ai' },
    }),
}))

// WebSocket hook mock
const mockWsSendMessage = vi.fn()
vi.mock('@/hooks/use-chat-websocket', () => ({
    useChatWebSocket: () => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
        subscribe: vi.fn(),
        sendMessage: mockWsSendMessage,
        isConnected: false,
    }),
}))

// useFileAttachment mock — this is the key one for integration testing
const mockAddFiles = vi.fn()
const mockAddUrl = vi.fn()
const mockRemoveAttachment = vi.fn()
const mockClearAttachments = vi.fn()
let mockAttachedDocumentIds: string[] = []
let mockAttachments: Array<{ id: string; name: string; type: string; status: string; documentId?: string }> = []

vi.mock('@/hooks/use-file-attachment', () => ({
    useFileAttachment: () => ({
        attachments: mockAttachments,
        addFiles: mockAddFiles,
        addUrl: mockAddUrl,
        removeAttachment: mockRemoveAttachment,
        clearAttachments: mockClearAttachments,
        attachedDocumentIds: mockAttachedDocumentIds,
        isUploading: false,
        hasAttachments: mockAttachments.length > 0,
        attachmentCount: mockAttachments.length,
    }),
}))

// Mock child components to keep tests focused
vi.mock('@/components/chat/message-list', () => ({
    MessageList: () => <div data-testid="message-list" />,
}))

vi.mock('@/components/chat/chat-sessions-panel', () => ({
    ChatSessionsPanel: () => <div data-testid="sessions-panel" />,
}))

vi.mock('@/components/chat/document-selector-modal', () => ({
    DocumentSelectorModal: ({ open }: { open: boolean }) =>
        open ? <div data-testid="doc-selector-modal" /> : null,
}))

// ChatInput — render real component so we test integration
// InlineDropzone — render real component so drag-drop wiring is tested

describe('ChatPageContent — Attachment Integration', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockAttachedDocumentIds = []
        mockAttachments = []
    })

    it('should render the chat page with attachment-enabled input', () => {
        render(<ChatPageContent />)

        // Should have a textarea (from ChatInput)
        expect(screen.getByRole('textbox')).toBeInTheDocument()
        // Should have the attach button ("+")
        expect(screen.getByRole('button', { name: /attach/i })).toBeInTheDocument()
    })

    it('should show attachment chips when attachments exist', () => {
        mockAttachments = [
            { id: 'att_1', name: 'report.pdf', type: 'file', status: 'ready', documentId: 'doc-new-1' },
        ]

        render(<ChatPageContent />)

        expect(screen.getByText('report.pdf')).toBeInTheDocument()
    })

    it('should merge attached doc IDs with selected doc IDs on send', async () => {
        mockAttachedDocumentIds = ['doc-new-1', 'doc-new-2']

        render(<ChatPageContent />)

        const textarea = screen.getByRole('textbox')
        fireEvent.change(textarea, { target: { value: 'Hello from test' } })
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        await waitFor(() => {
            // Should have called setSelectedDocumentIds with merged IDs
            expect(mockSetSelectedDocumentIds).toHaveBeenCalledWith(
                expect.arrayContaining(['existing-doc-1', 'doc-new-1', 'doc-new-2'])
            )
        })
    })

    it('should clear attachments after sending a message', async () => {
        mockAttachedDocumentIds = ['doc-new-1']

        render(<ChatPageContent />)

        const textarea = screen.getByRole('textbox')
        fireEvent.change(textarea, { target: { value: 'Test message' } })
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        await waitFor(() => {
            expect(mockClearAttachments).toHaveBeenCalled()
        })
    })

    it('should call sendMessage with the input value', async () => {
        render(<ChatPageContent />)

        const textarea = screen.getByRole('textbox')
        fireEvent.change(textarea, { target: { value: 'What is RAG?' } })
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        await waitFor(() => {
            expect(mockSendMessage).toHaveBeenCalledWith('What is RAG?', mockWsSendMessage)
        })
    })

    it('should not merge IDs when no inline attachments', async () => {
        mockAttachedDocumentIds = [] // no attachments

        render(<ChatPageContent />)

        const textarea = screen.getByRole('textbox')
        fireEvent.change(textarea, { target: { value: 'Simple query' } })
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        await waitFor(() => {
            expect(mockSendMessage).toHaveBeenCalled()
        })

        // setSelectedDocumentIds should NOT have been called for merge
        // (only called when mergedDocIds differs from selectedDocumentIds)
        expect(mockSetSelectedDocumentIds).not.toHaveBeenCalled()
    })

    it('should show empty state with logo and suggestion pills when no messages', () => {
        render(<ChatPageContent />)

        // Logo-centered landing layout (no heading text — logo IS the welcome)
        expect(screen.getByTestId('leepi-logo')).toBeInTheDocument()
        // Suggestion pills still rendered inside the input topSlot
        expect(screen.getByText('Upload documents or media')).toBeInTheDocument()
        expect(screen.getByText('Transcribe audio or video')).toBeInTheDocument()
    })

    it('should not show source filter badge or web search indicator in action bar', () => {
        mockChatState.webSearchEnabled = true
        render(<ChatPageContent />)

        // Source filter badge and web search indicator removed — managed via attachment menu only
        expect(screen.queryByText('1 source')).not.toBeInTheDocument()
        expect(screen.queryByText('Web search on')).not.toBeInTheDocument()

        // Restore for other tests
        mockChatState.webSearchEnabled = false
    })

    it('should auto-select uploaded files immediately without sending a message', async () => {
        // Simulate file upload completing — attachedDocumentIds updates
        mockAttachedDocumentIds = ['doc-new-1']

        render(<ChatPageContent />)

        // Auto-select should fire immediately via useEffect — no send needed
        await waitFor(() => {
            expect(mockSetSelectedDocumentIds).toHaveBeenCalledWith(
                expect.arrayContaining(['existing-doc-1', 'doc-new-1'])
            )
        })
    })

    it('should auto-select second uploaded file while preserving first', async () => {
        // Both files uploaded — both should be auto-selected along with existing
        mockAttachedDocumentIds = ['doc-new-1', 'doc-new-2']

        render(<ChatPageContent />)

        await waitFor(() => {
            expect(mockSetSelectedDocumentIds).toHaveBeenCalledWith(
                expect.arrayContaining(['existing-doc-1', 'doc-new-1', 'doc-new-2'])
            )
        })
    })

    it('should deduplicate IDs when merging attachments with existing selection', async () => {
        // Same doc in both panel selection and attachments
        mockAttachedDocumentIds = ['existing-doc-1', 'doc-new-1']

        render(<ChatPageContent />)

        const textarea = screen.getByRole('textbox')
        fireEvent.change(textarea, { target: { value: 'Dedup test' } })
        fireEvent.keyDown(textarea, { key: 'Enter', shiftKey: false })

        await waitFor(() => {
            if (mockSetSelectedDocumentIds.mock.calls.length > 0) {
                const mergedIds = mockSetSelectedDocumentIds.mock.calls[0][0]
                // Should be deduplicated — 'existing-doc-1' appears once
                const uniqueCount = new Set(mergedIds).size
                expect(uniqueCount).toBe(mergedIds.length)
            }
        })
    })
})
