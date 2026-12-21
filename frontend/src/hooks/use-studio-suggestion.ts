/**
 * Hook that determines when and what Studio suggestion to show below chat messages.
 *
 * Dual trigger logic:
 * - Strong content match (≥ 0.8 confidence, 2+ keyword hits): shows immediately
 * - Count-based interval (every 4th assistant message): shows weaker match or fallback
 *
 * Classifies the CURRENT exchange only (latest user + assistant), not historical.
 */

import { useMemo } from 'react'
import { classifyIntent, getFallbackSuggestion, type StudioSuggestion } from '@/lib/studio-suggestion-classifier'
import { getConfidenceTier } from '@/config/chat-confidence'
import type { Message } from '@/types/chat'

/** Show a suggestion every N assistant messages (count-based trigger). */
const SUGGESTION_INTERVAL = 4

/** Minimum confidence for immediate show (without waiting for interval). */
const STRONG_MATCH_THRESHOLD = 0.8

interface UseStudioSuggestionOptions {
    messages: Message[]
    isStreaming: boolean
}

/**
 * Returns a StudioSuggestion when appropriate, or null.
 *
 * @param options.messages - Current chat messages array.
 * @param options.isStreaming - Whether the assistant is currently streaming.
 */
export function useStudioSuggestion({
    messages,
    isStreaming,
}: UseStudioSuggestionOptions): StudioSuggestion | null {
    return useMemo(() => {
        // Guard: no suggestion while streaming
        if (isStreaming) return null

        // Guard: need at least a user + assistant pair
        if (messages.length < 2) return null

        // Guard: last message must be from assistant
        const lastMessage = messages[messages.length - 1]
        if (lastMessage.role !== 'assistant') return null

        // Guard: only show on normal confidence (not no_results or low)
        const confidenceTier = getConfidenceTier(
            lastMessage.confidenceScore,
            lastMessage.content,
            lastMessage.sources?.length ?? 0,
        )
        if (confidenceTier !== 'normal') return null

        // Find the current exchange: latest user message + latest assistant response
        let latestUserContent = ''
        for (let i = messages.length - 2; i >= 0; i--) {
            if (messages[i].role === 'user') {
                latestUserContent = messages[i].content
                break
            }
        }

        // Count assistant messages
        const assistantCount = messages.filter(m => m.role === 'assistant').length

        // Content-based classification on the current exchange
        const contentMatch = classifyIntent(latestUserContent, lastMessage.content)

        // Strong match (≥ 0.8) → show immediately regardless of count
        if (contentMatch && contentMatch.confidence >= STRONG_MATCH_THRESHOLD) {
            return contentMatch
        }

        // Count-based: only at interval boundaries
        if (assistantCount > 0 && assistantCount % SUGGESTION_INTERVAL === 0) {
            // Prefer content match (even weak) at interval
            if (contentMatch) {
                return contentMatch
            }

            // No content match → rotate through fallback templates
            const cycleIndex = (assistantCount / SUGGESTION_INTERVAL) - 1
            return getFallbackSuggestion(cycleIndex)
        }

        return null
    }, [messages, isStreaming])
}
