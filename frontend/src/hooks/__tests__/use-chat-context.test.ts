import { describe, it, expect } from 'vitest'
import { renderHook } from '@testing-library/react'
import { useChatContext } from '../use-chat-context'
import type { Document } from '@/stores/documents-store'

function makeDoc(overrides: Partial<Document> = {}): Document {
    return {
        id: '1',
        title: 'Test Doc',
        filename: 'test.pdf',
        fileType: 'pdf',
        fileSize: 1000,
        status: 'completed',
        createdAt: '2025-01-01',
        ...overrides,
    }
}

const baseOptions = {
    documents: [] as Document[],
    selectedDocumentIds: [] as string[],
    isEmpty: true,
    isAuthenticated: true,
    hasMessages: false,
}

describe('useChatContext', () => {
    // ── Placeholder ─────────────────────────────────────────────

    describe('placeholder', () => {
        it('returns unauthenticated placeholder when not authenticated', () => {
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, isAuthenticated: false }),
            )
            expect(result.current.placeholder).toBe(
                'Turn your files into answers, apps, and insights...',
            )
        })

        it('returns no-sources placeholder when 0 documents', () => {
            const { result } = renderHook(() => useChatContext(baseOptions))
            expect(result.current.placeholder).toBe(
                'Upload a file, paste a URL, or ask anything...',
            )
        })

        it('returns single-source placeholder with title for 1 doc', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [makeDoc({ title: 'Q3 Report' })],
                }),
            )
            expect(result.current.placeholder).toBe('Ask about Q3 Report...')
        })

        it('truncates long titles in single-source placeholder', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [
                        makeDoc({
                            title: 'A Very Long Document Title That Exceeds The Limit',
                        }),
                    ],
                }),
            )
            expect(result.current.placeholder).toContain('Ask about')
            expect(result.current.placeholder).toContain('...')
            expect(result.current.placeholder.length).toBeLessThan(50)
        })

        it('returns count placeholder for 2-5 documents', () => {
            const docs = Array.from({ length: 3 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.placeholder).toBe(
                'Search across your 3 sources...',
            )
        })

        it('returns library placeholder for 6+ documents', () => {
            const docs = Array.from({ length: 8 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.placeholder).toBe('Search your library...')
        })

        it('returns filter placeholder when documents selected', () => {
            const docs = Array.from({ length: 5 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: docs,
                    selectedDocumentIds: ['0', '1', '2'],
                }),
            )
            expect(result.current.placeholder).toBe(
                'Search across 3 selected sources...',
            )
        })

        it('returns active chat placeholder when has messages', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [makeDoc()],
                    isEmpty: false,
                    hasMessages: true,
                }),
            )
            expect(result.current.placeholder).toBe('Ask Leepi anything...')
        })
    })

    // ── Suggestions ─────────────────────────────────────────────

    describe('suggestions', () => {
        it('returns action pills when no documents', () => {
            const { result } = renderHook(() => useChatContext(baseOptions))
            expect(result.current.suggestions).toHaveLength(4)
            expect(result.current.suggestions[0].action.type).toBe('upload')
            expect(result.current.suggestions[1].action.type).toBe('upload')
            expect(result.current.suggestions[2].action.type).toBe('url')
            expect(result.current.suggestions[3].action.type).toBe('send')
        })

        it('returns type-specific pills for single source', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [makeDoc({ title: 'Report' })],
                }),
            )
            expect(result.current.suggestions).toHaveLength(3)
            expect(
                result.current.suggestions.every((s) => s.action.type === 'send'),
            ).toBe(true)
            expect(result.current.suggestions[0].title).toContain('Report')
        })

        it('returns cross-source pills for multiple sources', () => {
            const docs = Array.from({ length: 3 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.suggestions).toHaveLength(3)
            expect(result.current.suggestions[0].title).toBe('Summarize')
            expect(result.current.suggestions[1].title).toBe('Compare')
            expect(result.current.suggestions[2].title).toBe('Find insights')
        })

        it('adapts single-source pill title for images', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [
                        makeDoc({ title: 'photo.jpg', fileType: 'jpg' }),
                    ],
                }),
            )
            expect(result.current.suggestions[1].title).toContain('image')
        })

        it('adapts single-source pill title for spreadsheets', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [
                        makeDoc({ title: 'data.xlsx', fileType: 'xlsx' }),
                    ],
                }),
            )
            expect(result.current.suggestions[1].title).toContain('spreadsheet')
        })
    })

    // ── Empty State ─────────────────────────────────────────────

    describe('emptyState', () => {
        it('returns get-started state when no documents', () => {
            const { result } = renderHook(() => useChatContext(baseOptions))
            expect(result.current.emptyState.heading).toBe(
                'Get started with Leepi',
            )
            expect(result.current.emptyState.description).toContain(
                'Upload sources',
            )
        })

        it('returns help state when has documents', () => {
            const { result } = renderHook(() =>
                useChatContext({
                    ...baseOptions,
                    documents: [makeDoc()],
                }),
            )
            expect(result.current.emptyState.heading).toBe(
                'How can I help you today?',
            )
            expect(result.current.emptyState.description).toContain('sources')
        })

        it('returns KB nudge state for 1-3 documents', () => {
            const docs = Array.from({ length: 2 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.emptyState.description).toContain(
                'Upload more files',
            )
        })

        it('does NOT show KB nudge for 4+ documents', () => {
            const docs = Array.from({ length: 5 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.emptyState.description).not.toContain(
                'Upload more sources',
            )
        })
    })

    // ── docCount ─────────────────────────────────────────────────

    describe('docCount', () => {
        it('returns docCount matching documents.length', () => {
            const docs = Array.from({ length: 3 }, (_, i) =>
                makeDoc({ id: String(i), title: `Doc ${i}` }),
            )
            const { result } = renderHook(() =>
                useChatContext({ ...baseOptions, documents: docs }),
            )
            expect(result.current.docCount).toBe(3)
        })

        it('returns 0 when no documents', () => {
            const { result } = renderHook(() => useChatContext(baseOptions))
            expect(result.current.docCount).toBe(0)
        })
    })
})
