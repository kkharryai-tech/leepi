/**
 * Tests for useChatWebSocket hook — connection lifecycle, message routing,
 * reconnection with exponential backoff, keepalive pings.
 */
import { renderHook, act } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'

// ─── MockWebSocket ───

let wsInstances: MockWebSocket[] = []

class MockWebSocket {
    static OPEN = 1
    static CLOSED = 3
    static CONNECTING = 0

    url: string
    readyState = MockWebSocket.CONNECTING
    onopen: ((ev: any) => void) | null = null
    onclose: ((ev: any) => void) | null = null
    onmessage: ((ev: any) => void) | null = null
    onerror: ((ev: any) => void) | null = null
    sent: string[] = []

    constructor(url: string) {
        this.url = url
        wsInstances.push(this)
    }

    send(data: string) {
        this.sent.push(data)
    }

    close(code?: number, reason?: string) {
        this.readyState = MockWebSocket.CLOSED
        if (this.onclose) {
            this.onclose({ code: code ?? 1000, reason: reason ?? '' })
        }
    }

    // Test helper: simulate server opening
    simulateOpen() {
        this.readyState = MockWebSocket.OPEN
        this.onopen?.({})
    }

    // Test helper: simulate server message
    simulateMessage(data: any) {
        this.onmessage?.({ data: JSON.stringify(data) })
    }

    // Test helper: simulate server close
    simulateClose(code = 1006, reason = '') {
        this.readyState = MockWebSocket.CLOSED
        this.onclose?.({ code, reason })
    }

    // Test helper: simulate error
    simulateError() {
        this.onerror?.({})
    }
}

vi.stubGlobal('WebSocket', MockWebSocket)

// Stub env var
vi.stubEnv('NEXT_PUBLIC_BACKEND_URL', 'https://api.test.com')

// Mock auth store for logout testing
const mockLogout = vi.fn()
vi.mock('@/stores/auth-store', () => {
    const useAuth: any = () => ({ isAuthenticated: true })
    useAuth.getState = () => ({ logout: mockLogout, isAuthenticated: true })
    useAuth.persist = { hasHydrated: () => true, onFinishHydration: () => () => {} }
    return { useAuth }
})

import { useChatWebSocket, deriveWsUrl } from '../use-chat-websocket'

describe('deriveWsUrl', () => {
    it('should convert https to wss', () => {
        expect(deriveWsUrl('https://api.test.com/api/v1', 'client-1'))
            .toBe('wss://api.test.com/api/v1/chat/ws/client-1')
    })

    it('should convert http to ws', () => {
        expect(deriveWsUrl('http://localhost:8001/api/v1', 'c-2'))
            .toBe('ws://localhost:8001/api/v1/chat/ws/c-2')
    })

    it('should strip trailing slash', () => {
        expect(deriveWsUrl('https://api.test.com/api/v1/', 'c-3'))
            .toBe('wss://api.test.com/api/v1/chat/ws/c-3')
    })
})

describe('useChatWebSocket', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        vi.useFakeTimers()
        wsInstances = []
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    // ─── Connect / Disconnect ───

    it('connect should create WebSocket', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
        })

        expect(wsInstances).toHaveLength(1)
        expect(wsInstances[0].url).toContain('chat/ws/client-1')
    })

    it('connect should set isConnected=true on open', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
        })

        expect(result.current.isConnected).toBe(false)

        act(() => {
            wsInstances[0].simulateOpen()
        })

        expect(result.current.isConnected).toBe(true)
    })

    it('disconnect should close WS and set isConnected=false', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        expect(result.current.isConnected).toBe(true)

        act(() => {
            result.current.disconnect()
        })

        expect(result.current.isConnected).toBe(false)
    })

    it('should not create duplicate connections when already open', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            result.current.connect('client-1')
        })

        // Only one WS created (second connect is a no-op)
        expect(wsInstances).toHaveLength(1)
    })

    // ─── Message Routing ───

    it('should call onStart callback for start messages', () => {
        const onStart = vi.fn()
        const { result } = renderHook(() => useChatWebSocket({ onStart }))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'start', payload: { messageId: 'm-1', sessionId: 's-1' } })
        })

        expect(onStart).toHaveBeenCalledWith({ messageId: 'm-1', sessionId: 's-1' })
    })

    it('should call onToken callback for token messages', () => {
        const onToken = vi.fn()
        const { result } = renderHook(() => useChatWebSocket({ onToken }))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'token', payload: { token: 'Hello', messageId: 'm-1' } })
        })

        expect(onToken).toHaveBeenCalledWith({ token: 'Hello', messageId: 'm-1' })
    })

    it('should call onDone callback for done messages', () => {
        const onDone = vi.fn()
        const { result } = renderHook(() => useChatWebSocket({ onDone }))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'done', payload: { messageId: 'm-1', totalTokens: 150 } })
        })

        expect(onDone).toHaveBeenCalledWith({ messageId: 'm-1', totalTokens: 150 })
    })

    it('should call onSources callback for sources messages', () => {
        const onSources = vi.fn()
        const { result } = renderHook(() => useChatWebSocket({ onSources }))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'sources', payload: { messageId: 'm-1', citations: [{ id: 'c-1' }] } })
        })

        expect(onSources).toHaveBeenCalledWith({ messageId: 'm-1', citations: [{ id: 'c-1' }] })
    })

    it('should call onError callback for error messages', () => {
        const onError = vi.fn()
        const { result } = renderHook(() => useChatWebSocket({ onError }))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'error', payload: { message: 'Rate limited', code: '429' } })
        })

        expect(onError).toHaveBeenCalledWith({ message: 'Rate limited', code: '429' })
    })

    it('should silently handle pong/subscribed/typing_update', () => {
        const callbacks = { onStart: vi.fn(), onToken: vi.fn(), onDone: vi.fn(), onError: vi.fn() }
        const { result } = renderHook(() => useChatWebSocket(callbacks))

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
            wsInstances[0].simulateMessage({ type: 'pong' })
            wsInstances[0].simulateMessage({ type: 'subscribed' })
            wsInstances[0].simulateMessage({ type: 'typing_update' })
        })

        expect(callbacks.onStart).not.toHaveBeenCalled()
        expect(callbacks.onToken).not.toHaveBeenCalled()
        expect(callbacks.onDone).not.toHaveBeenCalled()
        expect(callbacks.onError).not.toHaveBeenCalled()
    })

    // ─── Reconnection ───

    it('should reconnect on unexpected close', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            wsInstances[0].simulateClose(1006, 'Abnormal')
        })

        // After backoff delay, should attempt reconnection
        act(() => {
            vi.advanceTimersByTime(2000)
        })

        expect(wsInstances.length).toBeGreaterThanOrEqual(2)
    })

    it('should NOT reconnect on intentional disconnect', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            result.current.disconnect()
        })

        act(() => {
            vi.advanceTimersByTime(5000)
        })

        // Only the original WS created
        expect(wsInstances).toHaveLength(1)
    })

    it('should NOT reconnect on auth rejection (code 4001)', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            wsInstances[0].simulateClose(4001, 'Auth rejected')
        })

        act(() => {
            vi.advanceTimersByTime(5000)
        })

        // Should NOT reconnect — just stop
        expect(wsInstances).toHaveLength(1)
    })

    it('should NEVER call logout on WS 4001 (REST 401 is the logout trigger)', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            wsInstances[0].simulateClose(4001, 'Auth rejected')
        })

        expect(mockLogout).not.toHaveBeenCalled()
    })

    it('should not logout on 4001 even without prior open', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
        })

        act(() => {
            wsInstances[0].simulateClose(4001, 'Auth rejected')
        })

        expect(mockLogout).not.toHaveBeenCalled()
    })

    it('should NOT call logout for normal WS close codes (1000, 1001)', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            wsInstances[0].simulateClose(1000, 'Normal close')
        })

        expect(mockLogout).not.toHaveBeenCalled()
    })

    // ─── Send ───

    it('sendMessage should send JSON with correct payload', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        const success = result.current.sendMessage({
            sessionId: 's-1',
            content: 'Hello',
            documentIds: ['doc-1'],
            webSearchEnabled: true,
        })

        expect(success).toBe(true)
        const sent = JSON.parse(wsInstances[0].sent[0])
        expect(sent.type).toBe('message')
        expect(sent.payload.session_id).toBe('s-1')
        expect(sent.payload.content).toBe('Hello')
        expect(sent.payload.document_ids).toEqual(['doc-1'])
        expect(sent.payload.web_search_enabled).toBe(true)
    })

    it('sendMessage should return false when not connected', () => {
        const { result } = renderHook(() => useChatWebSocket())

        const success = result.current.sendMessage({
            sessionId: 's-1',
            content: 'Hello',
        })

        expect(success).toBe(false)
    })

    it('subscribe should send subscribe message', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            result.current.subscribe('session-1')
        })

        const sent = JSON.parse(wsInstances[0].sent[0])
        expect(sent.type).toBe('subscribe')
        expect(sent.payload.session_id).toBe('session-1')
    })

    // ─── Keepalive ───

    it('should send ping every 30s when connected', () => {
        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        act(() => {
            vi.advanceTimersByTime(30000)
        })

        const pings = wsInstances[0].sent.filter(s => JSON.parse(s).type === 'ping')
        expect(pings).toHaveLength(1)

        act(() => {
            vi.advanceTimersByTime(30000)
        })

        const pings2 = wsInstances[0].sent.filter(s => JSON.parse(s).type === 'ping')
        expect(pings2).toHaveLength(2)
    })

    // ─── Cleanup ───

    it('should clean up on unmount', () => {
        const { result, unmount } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-1')
            wsInstances[0].simulateOpen()
        })

        unmount()

        // WS should be closed
        expect(wsInstances[0].readyState).toBe(MockWebSocket.CLOSED)
    })
})

describe('WebSocket URL fallback', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        vi.useFakeTimers()
        wsInstances = []
    })

    afterEach(() => {
        vi.useRealTimers()
        // Restore the env var for other tests
        vi.stubEnv('NEXT_PUBLIC_BACKEND_URL', 'https://api.test.com')
    })

    it('should connect using fallback URL when NEXT_PUBLIC_BACKEND_URL is not set', () => {
        // Remove the env var
        vi.stubEnv('NEXT_PUBLIC_BACKEND_URL', '')

        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-fallback')
        })

        // Should still create a WS (using fallback URL), not silently fail
        expect(wsInstances).toHaveLength(1)
        expect(wsInstances[0].url).toContain('chat/ws/client-fallback')
        expect(wsInstances[0].url).toContain('llm-production')
    })

    it('should prefer NEXT_PUBLIC_BACKEND_URL when set', () => {
        vi.stubEnv('NEXT_PUBLIC_BACKEND_URL', 'https://custom-backend.example.com')

        const { result } = renderHook(() => useChatWebSocket())

        act(() => {
            result.current.connect('client-custom')
        })

        expect(wsInstances).toHaveLength(1)
        expect(wsInstances[0].url).toContain('custom-backend.example.com')
        expect(wsInstances[0].url).not.toContain('llm-production-5b10')
    })
})
