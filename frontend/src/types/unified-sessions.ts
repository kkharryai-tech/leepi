/**
 * Unified session types for recent sessions display.
 *
 * Research has been merged into Chat — all sessions are now chat sessions.
 * This type is kept for backward compatibility with components that reference it.
 */

// ============================================================================
// Unified Session Type (for homepage recent sessions)
// ============================================================================

export interface UnifiedSession {
    id: string
    type: 'chat'
    title: string | null
    createdAt: string
    updatedAt: string | null
    messageCount: number
    lastMessageAt?: string | null
}

// ============================================================================
// Converter Function (Chat → Unified)
// ============================================================================

export function toUnifiedSession(
    session: any,
    type: 'chat' = 'chat'
): UnifiedSession {
    return {
        id: session.id,
        type,
        title: session.title,
        createdAt: session.createdAt,
        updatedAt: session.updatedAt,
        messageCount: session.messageCount || 0,
    }
}

// ============================================================================
// Helper to sort recent sessions
// ============================================================================

export function mergeRecentSessions(
    chatSessions: any[],
    limit = 10
): UnifiedSession[] {
    const unified = chatSessions.map(s => toUnifiedSession(s, 'chat'))

    return unified
        .sort((a, b) => {
            const aDate = new Date(a.updatedAt || a.createdAt).getTime()
            const bDate = new Date(b.updatedAt || b.createdAt).getTime()
            return bDate - aDate // Most recent first
        })
        .slice(0, limit)
}
