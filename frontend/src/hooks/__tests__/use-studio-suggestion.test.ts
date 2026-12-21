/**
 * Tests for use-studio-suggestion hook — trigger logic for showing
 * Studio suggestion pills below chat messages.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook } from '@testing-library/react'
import { useStudioSuggestion } from '../use-studio-suggestion'
import type { Message } from '@/types/chat'

// Mock the classifier
vi.mock('@/lib/studio-suggestion-classifier', () => ({
    classifyIntent: vi.fn(),
    getFallbackSuggestion: vi.fn(),
}))

// Mock chat-confidence
vi.mock('@/config/chat-confidence', () => ({
    getConfidenceTier: vi.fn(() => 'normal'),
}))

import { classifyIntent, getFallbackSuggestion } from '@/lib/studio-suggestion-classifier'
import { getConfidenceTier } from '@/config/chat-confidence'

const mockedClassify = vi.mocked(classifyIntent)
const mockedFallback = vi.mocked(getFallbackSuggestion)
const mockedGetTier = vi.mocked(getConfidenceTier)

// Helper to create messages
function makeMessages(pairs: Array<{ user: string; assistant: string; confidence?: number; sources?: any[] }>): Message[] {
    const msgs: Message[] = []
    for (const pair of pairs) {
        msgs.push({ id: `u-${msgs.length}`, role: 'user', content: pair.user })
        msgs.push({
            id: `a-${msgs.length}`,
            role: 'assistant',
            content: pair.assistant,
            confidenceScore: pair.confidence,
            sources: pair.sources ?? [{ title: 'src', url: '' }],
        })
    }
    return msgs
}

const MOCK_SUGGESTION = {
    template: { id: 'flashcard_generator', name: 'flashcard_generator', displayName: 'Flashcard Generator', description: 'Generate flashcards', prompt: 'Create flashcards' } as any,
    actionLabel: 'Create flashcards in Studio',
    confidence: 0.84,
    matchedIntent: 'study',
}

const MOCK_WEAK_SUGGESTION = {
    ...MOCK_SUGGESTION,
    confidence: 0.6,
}

const MOCK_FALLBACK = {
    template: { id: 'executive_brief', name: 'executive_brief', displayName: 'Executive Brief', description: 'A brief', prompt: 'Summarize' } as any,
    actionLabel: 'Try Executive Brief in Studio',
    confidence: 0.5,
    matchedIntent: 'fallback',
}

beforeEach(() => {
    vi.clearAllMocks()
    mockedGetTier.mockReturnValue('normal')
})

describe('useStudioSuggestion', () => {
    // ── Guard conditions ──

    it('returns null when streaming', () => {
        const messages = makeMessages([{ user: 'hello', assistant: 'hi' }])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: true }))
        expect(result.current).toBeNull()
    })

    it('returns null when fewer than 2 messages', () => {
        const messages: Message[] = [{ id: 'u-0', role: 'user', content: 'hello' }]
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
    })

    it('returns null when last message is user (not assistant)', () => {
        const messages: Message[] = [
            { id: 'u-0', role: 'user', content: 'hello' },
            { id: 'a-1', role: 'assistant', content: 'hi' },
            { id: 'u-2', role: 'user', content: 'another question' },
        ]
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
    })

    it('returns null when confidence tier is no_results', () => {
        mockedGetTier.mockReturnValue('no_results')
        const messages = makeMessages([{ user: 'hello', assistant: 'sorry no results' }])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
    })

    it('returns null when confidence tier is low', () => {
        mockedGetTier.mockReturnValue('low')
        const messages = makeMessages([{ user: 'hello', assistant: 'not sure about this' }])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
    })

    // ── Strong content match (≥ 0.8) shows immediately ──

    it('shows strong content match immediately on any message count', () => {
        mockedClassify.mockReturnValue(MOCK_SUGGESTION) // confidence 0.84 ≥ 0.8
        const messages = makeMessages([{ user: 'make flashcards from this', assistant: 'Here are concepts...' }])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).not.toBeNull()
        expect(result.current!.matchedIntent).toBe('study')
        expect(result.current!.confidence).toBe(0.84)
    })

    it('classifies using CURRENT exchange only — passes latest user+assistant to classifier', () => {
        mockedClassify.mockReturnValue(MOCK_SUGGESTION)
        const messages = makeMessages([
            { user: 'tell me about weather', assistant: 'The weather is sunny' },
            { user: 'make flashcards', assistant: 'Here are flashcard concepts' },
        ])
        renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(mockedClassify).toHaveBeenCalledWith('make flashcards', 'Here are flashcard concepts')
    })

    // ── Weak content match (< 0.8) only at interval ──

    it('does NOT show weak match (< 0.8) on non-interval message', () => {
        mockedClassify.mockReturnValue(MOCK_WEAK_SUGGESTION) // confidence 0.6 < 0.8
        // 1 assistant message — not at interval (4)
        const messages = makeMessages([{ user: 'study this', assistant: 'ok' }])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
    })

    it('shows weak match at interval (4th assistant message)', () => {
        mockedClassify.mockReturnValue(MOCK_WEAK_SUGGESTION)
        const messages = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'study this', assistant: 'here is some content' },
        ])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).not.toBeNull()
        expect(result.current!.matchedIntent).toBe('study')
    })

    // ── Fallback at interval when no content match ──

    it('shows fallback at 4th assistant message when no keyword match', () => {
        mockedClassify.mockReturnValue(null)
        mockedFallback.mockReturnValue(MOCK_FALLBACK)
        const messages = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'q4', assistant: 'a4' },
        ])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).not.toBeNull()
        expect(result.current!.matchedIntent).toBe('fallback')
    })

    it('does NOT show fallback on non-interval message', () => {
        mockedClassify.mockReturnValue(null)
        const messages = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
        ])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).toBeNull()
        expect(mockedFallback).not.toHaveBeenCalled()
    })

    it('shows fallback at 8th assistant message (second interval)', () => {
        mockedClassify.mockReturnValue(null)
        mockedFallback.mockReturnValue(MOCK_FALLBACK)
        const messages = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'q4', assistant: 'a4' },
            { user: 'q5', assistant: 'a5' },
            { user: 'q6', assistant: 'a6' },
            { user: 'q7', assistant: 'a7' },
            { user: 'q8', assistant: 'a8' },
        ])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current).not.toBeNull()
        expect(result.current!.matchedIntent).toBe('fallback')
    })

    it('passes correct cycleIndex to getFallbackSuggestion', () => {
        mockedClassify.mockReturnValue(null)
        mockedFallback.mockReturnValue(MOCK_FALLBACK)
        // 4th assistant = cycleIndex 0
        const messages4 = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'q4', assistant: 'a4' },
        ])
        renderHook(() => useStudioSuggestion({ messages: messages4, isStreaming: false }))
        expect(mockedFallback).toHaveBeenCalledWith(0)

        vi.clearAllMocks()
        mockedGetTier.mockReturnValue('normal')
        mockedClassify.mockReturnValue(null)
        mockedFallback.mockReturnValue(MOCK_FALLBACK)

        // 8th assistant = cycleIndex 1
        const messages8 = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'q4', assistant: 'a4' },
            { user: 'q5', assistant: 'a5' },
            { user: 'q6', assistant: 'a6' },
            { user: 'q7', assistant: 'a7' },
            { user: 'q8', assistant: 'a8' },
        ])
        renderHook(() => useStudioSuggestion({ messages: messages8, isStreaming: false }))
        expect(mockedFallback).toHaveBeenCalledWith(1)
    })

    // ── Priority: strong content > interval content > interval fallback ──

    it('strong match takes priority over interval fallback', () => {
        mockedClassify.mockReturnValue(MOCK_SUGGESTION) // 0.84 ≥ 0.8
        const messages = makeMessages([
            { user: 'q1', assistant: 'a1' },
            { user: 'q2', assistant: 'a2' },
            { user: 'q3', assistant: 'a3' },
            { user: 'make flashcards', assistant: 'concepts...' },
        ])
        const { result } = renderHook(() => useStudioSuggestion({ messages, isStreaming: false }))
        expect(result.current!.matchedIntent).toBe('study')
        expect(mockedFallback).not.toHaveBeenCalled()
    })

    // ── Empty messages edge case ──

    it('returns null for empty messages array', () => {
        const { result } = renderHook(() => useStudioSuggestion({ messages: [], isStreaming: false }))
        expect(result.current).toBeNull()
    })
})
