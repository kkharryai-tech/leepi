/**
 * WebSocket connection manager for real-time chat streaming.
 *
 * Provides a hook that manages a native WebSocket connection to the backend
 * chat endpoint. Handles reconnection with exponential backoff, keepalive
 * pings, and message routing to callbacks.
 *
 * The JWT access token is delivered via httpOnly cookie automatically on
 * same-origin or cross-origin (SameSite=None; Secure) WebSocket upgrades.
 *
 * @returns Connection state and control functions
 */

import { useRef, useCallback, useState, useEffect } from 'react'
import { useAuth } from '@/stores/auth-store'

/** Message types matching backend WSMessageType */
type ServerMessageType =
    | 'pong'
    | 'start'
    | 'token'
    | 'done'
    | 'error'
    | 'sources'
    | 'sections'
    | 'subscribed'
    | 'typing_update'

interface ServerMessage {
    type: ServerMessageType
    payload?: any
}

interface WsCallbacks {
    onStart?: (payload: { messageId: string; sessionId: string }) => void
    onToken?: (payload: { token: string; messageId: string }) => void
    onDone?: (payload: { messageId: string; totalTokens?: number }) => void
    onSources?: (payload: { messageId: string; citations: any[] }) => void
    onSections?: (payload: { message_id: string; sections: any[] }) => void
    onError?: (payload: { message: string; code?: string }) => void
    onReconnect?: () => void
}

interface SendMessagePayload {
    sessionId: string
    content: string
    documentIds?: string[]
    webSearchEnabled?: boolean
}

const MAX_RECONNECT_ATTEMPTS = 10
const INITIAL_RECONNECT_DELAY_MS = 1000
const MAX_RECONNECT_DELAY_MS = 30000
const RECONNECT_JITTER_MS = 500
const PING_INTERVAL_MS = 30000

/**
 * Derives a WebSocket URL from the API base URL.
 *
 * Replaces https:// with wss:// (or http:// with ws://) and appends the
 * chat WebSocket path.
 *
 * @param apiBaseUrl - The REST API base URL (e.g. https://api.leepi.ai/api/v1)
 * @param clientId - Unique client identifier for this connection
 * @returns The full WebSocket URL
 */
export function deriveWsUrl(apiBaseUrl: string, clientId: string): string {
    let wsBase = apiBaseUrl
        .replace(/^https:\/\//, 'wss://')
        .replace(/^http:\/\//, 'ws://')

    // Strip trailing slash
    wsBase = wsBase.replace(/\/$/, '')

    return `${wsBase}/chat/ws/${clientId}`
}

export function useChatWebSocket(callbacks: WsCallbacks = {}) {
    const wsRef = useRef<WebSocket | null>(null)
    const callbacksRef = useRef(callbacks)
    const pingIntervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
    const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null)
    const reconnectAttemptsRef = useRef(0)
    const clientIdRef = useRef<string>('')
    const intentionalCloseRef = useRef(false)

    const [isConnected, setIsConnected] = useState(false)
    const [isReconnecting, setIsReconnecting] = useState(false)

    // Keep callbacks ref fresh without triggering reconnections
    useEffect(() => {
        callbacksRef.current = callbacks
    }, [callbacks])

    const cleanup = useCallback(() => {
        if (pingIntervalRef.current) {
            clearInterval(pingIntervalRef.current)
            pingIntervalRef.current = null
        }
        if (reconnectTimeoutRef.current) {
            clearTimeout(reconnectTimeoutRef.current)
            reconnectTimeoutRef.current = null
        }
    }, [])

    const scheduleReconnect = useCallback(() => {
        if (intentionalCloseRef.current) return
        if (reconnectAttemptsRef.current >= MAX_RECONNECT_ATTEMPTS) {
            console.warn(`[WS] Max reconnect attempts (${MAX_RECONNECT_ATTEMPTS}) reached`)
            setIsReconnecting(false)
            return
        }

        setIsReconnecting(true)
        const jitter = Math.random() * RECONNECT_JITTER_MS
        const delay = Math.min(
            INITIAL_RECONNECT_DELAY_MS * Math.pow(2, reconnectAttemptsRef.current) + jitter,
            MAX_RECONNECT_DELAY_MS
        )
        reconnectAttemptsRef.current += 1

        console.info(`[WS] Reconnecting in ${delay}ms (attempt ${reconnectAttemptsRef.current})`)
        reconnectTimeoutRef.current = setTimeout(() => {
            connect(clientIdRef.current)
        }, delay)
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [])

    const handleMessage = useCallback((event: MessageEvent) => {
        try {
            const msg: ServerMessage = JSON.parse(event.data)
            const cb = callbacksRef.current

            switch (msg.type) {
                case 'start':
                    cb.onStart?.(msg.payload)
                    break
                case 'token':
                    cb.onToken?.(msg.payload)
                    break
                case 'done':
                    cb.onDone?.(msg.payload)
                    break
                case 'sources':
                    cb.onSources?.(msg.payload)
                    break
                case 'sections':
                    cb.onSections?.(msg.payload)
                    break
                case 'error':
                    cb.onError?.(msg.payload)
                    break
                case 'pong':
                case 'subscribed':
                case 'typing_update':
                    // Handled silently
                    break
                default:
                    console.debug(`[WS] Unknown message type: ${msg.type}`)
            }
        } catch (err) {
            console.error('[WS] Failed to parse message:', err)
        }
    }, [])

    const connect = useCallback((clientId: string) => {
        // Avoid duplicate connections
        if (wsRef.current?.readyState === WebSocket.OPEN) return

        clientIdRef.current = clientId
        intentionalCloseRef.current = false

        // WebSocket must connect directly to the backend — Next.js rewrites don't support WS.
        // Fallback mirrors next.config.ts rewrite target to prevent silent WS failure.
        const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL
            || 'https://api.example.com'
        if (!backendUrl) {
            console.error('[WS] NEXT_PUBLIC_BACKEND_URL is not set — cannot connect')
            return
        }
        const url = deriveWsUrl(`${backendUrl}/api/v1`, clientId)

        const ws = new WebSocket(url)
        wsRef.current = ws

        ws.onopen = () => {
            const wasReconnect = reconnectAttemptsRef.current > 0
            console.info('[WS] Connected')
            setIsConnected(true)
            setIsReconnecting(false)
            reconnectAttemptsRef.current = 0

            if (wasReconnect) {
                callbacksRef.current.onReconnect?.()
            }

            // Start keepalive ping
            pingIntervalRef.current = setInterval(() => {
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: 'ping' }))
                }
            }, PING_INTERVAL_MS)
        }

        ws.onclose = (event) => {
            console.info(`[WS] Closed (code=${event.code}, reason=${event.reason})`)
            setIsConnected(false)
            cleanup()

            // Auth rejection — do NOT logout from WS. The REST 401 handler is
            // the correct logout trigger. WS onopen fires before backend auth
            // check, so 4001 can arrive even with valid cookies (cross-origin
            // race). Just stop reconnecting to avoid noise.
            if (event.code === 4001) {
                console.warn('[WS] Auth rejected (4001), stopping reconnect')
                return
            }

            scheduleReconnect()
        }

        ws.onerror = () => {
            // onclose fires after onerror, so reconnection is handled there
            console.error('[WS] Connection error')
        }

        ws.onmessage = handleMessage
    }, [cleanup, handleMessage, scheduleReconnect])

    const disconnect = useCallback(() => {
        intentionalCloseRef.current = true
        cleanup()
        if (wsRef.current) {
            wsRef.current.close(1000, 'Client disconnect')
            wsRef.current = null
        }
        setIsConnected(false)
    }, [cleanup])

    const subscribe = useCallback((sessionId: string) => {
        if (wsRef.current?.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({
                type: 'subscribe',
                payload: { session_id: sessionId },
            }))
        }
    }, [])

    const sendMessage = useCallback((payload: SendMessagePayload) => {
        if (wsRef.current?.readyState !== WebSocket.OPEN) {
            console.warn('[WS] Cannot send — not connected')
            return false
        }

        wsRef.current.send(JSON.stringify({
            type: 'message',
            payload: {
                session_id: payload.sessionId,
                content: payload.content,
                ...(payload.documentIds?.length && { document_ids: payload.documentIds }),
                ...(payload.webSearchEnabled && { web_search_enabled: true }),
            },
        }))
        return true
    }, [])

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            intentionalCloseRef.current = true
            cleanup()
            if (wsRef.current) {
                wsRef.current.close(1000, 'Component unmount')
                wsRef.current = null
            }
        }
    }, [cleanup])

    return {
        connect,
        disconnect,
        subscribe,
        sendMessage,
        isConnected,
        isReconnecting,
    }
}
