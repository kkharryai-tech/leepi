/**
 * Context-aware placeholder, suggestions, and empty state copy for chat UI.
 *
 * Centralizes the logic that adapts UI text based on:
 * - Authentication state
 * - Number of sources (documents/URLs/videos)
 * - Type of most recent source
 * - Active document filters and chat state
 */

import { useMemo } from 'react'
import type { LucideIcon } from 'lucide-react'
import {
    Upload,
    Link,
    Youtube,
    FileText,
    MessageSquare,
    Search,
    Layers,
    Lightbulb,
    Music,
} from 'lucide-react'
import type { Document } from '@/stores/documents-store'

// ─── Types ──────────────────────────────────────────────────────────────────

export type SuggestionAction =
    | { type: 'send'; prompt: string }
    | { type: 'upload' }
    | { type: 'url' }
    | { type: 'library' }

export interface Suggestion {
    icon: LucideIcon
    title: string
    action: SuggestionAction
}

export interface EmptyState {
    heading: string
    description: string
}

interface UseChatContextOptions {
    documents: Document[]
    selectedDocumentIds: string[]
    isEmpty: boolean
    isAuthenticated: boolean
    hasMessages: boolean
}

interface UseChatContextReturn {
    placeholder: string
    suggestions: Suggestion[]
    emptyState: EmptyState
    docCount: number
}

// ─── Helpers ────────────────────────────────────────────────────────────────

function getSourceTypeLabel(doc: Document): string {
    if (doc.sourceType === 'youtube') return 'video'
    if (doc.sourceType === 'url') return 'page'
    const ft = doc.fileType?.toLowerCase()
    if (ft === 'pdf') return 'PDF'
    if (['docx', 'doc'].includes(ft)) return 'document'
    if (['xlsx', 'xls', 'csv'].includes(ft)) return 'spreadsheet'
    if (['png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'].includes(ft))
        return 'image'
    if (['pptx', 'ppt'].includes(ft)) return 'presentation'
    if (['mp3', 'wav', 'm4a', 'ogg', 'flac'].includes(ft)) return 'audio'
    if (['mp4', 'webm', 'mov', 'avi'].includes(ft)) return 'video'
    return 'file'
}

function truncateTitle(title: string, maxLen: number = 30): string {
    if (title.length <= maxLen) return title
    return title.slice(0, maxLen - 3) + '...'
}

// ─── Hook ───────────────────────────────────────────────────────────────────

export function useChatContext({
    documents,
    selectedDocumentIds,
    isAuthenticated,
    hasMessages,
}: UseChatContextOptions): UseChatContextReturn {
    return useMemo(() => {
        const docCount = documents.length
        const filterCount = selectedDocumentIds.length
        const recentDoc = docCount > 0 ? documents[0] : null

        // ── Placeholder ──────────────────────────────────────────
        let placeholder: string

        if (!isAuthenticated) {
            placeholder = 'Turn your files into answers, apps, and insights...'
        } else if (hasMessages) {
            placeholder = 'Ask Leepi anything...'
        } else if (filterCount > 0) {
            placeholder = `Search across ${filterCount} selected source${filterCount > 1 ? 's' : ''}...`
        } else if (docCount === 0) {
            placeholder = 'Upload a file, paste a URL, or ask anything...'
        } else if (docCount === 1 && recentDoc) {
            placeholder = `Ask about ${truncateTitle(recentDoc.title)}...`
        } else if (docCount <= 5) {
            placeholder = `Search across your ${docCount} sources...`
        } else {
            placeholder = 'Search your library...'
        }

        // ── Suggestions ──────────────────────────────────────────
        let suggestions: Suggestion[]

        if (docCount === 0) {
            suggestions = [
                {
                    icon: Upload,
                    title: 'Upload documents or media',
                    action: { type: 'upload' },
                },
                {
                    icon: Music,
                    title: 'Transcribe audio or video',
                    action: { type: 'upload' },
                },
                {
                    icon: Link,
                    title: 'Paste a URL or YouTube link',
                    action: { type: 'url' },
                },
                {
                    icon: MessageSquare,
                    title: 'Ask a general question',
                    action: {
                        type: 'send',
                        prompt: 'What can you help me with?',
                    },
                },
            ]
        } else if (docCount === 1 && recentDoc) {
            const label = getSourceTypeLabel(recentDoc)
            const name = truncateTitle(recentDoc.title, 20)
            suggestions = [
                {
                    icon: FileText,
                    title: `Summarize ${name}`,
                    action: {
                        type: 'send',
                        prompt: `Can you summarize the key points from "${recentDoc.title}"?`,
                    },
                },
                {
                    icon: Search,
                    title: `Key findings in this ${label}`,
                    action: {
                        type: 'send',
                        prompt: `What are the key findings or insights in "${recentDoc.title}"?`,
                    },
                },
                {
                    icon: MessageSquare,
                    title: `Ask about this ${label}`,
                    action: {
                        type: 'send',
                        prompt: `What are the main topics discussed in "${recentDoc.title}"?`,
                    },
                },
            ]
        } else {
            suggestions = [
                {
                    icon: FileText,
                    title: 'Summarize',
                    action: {
                        type: 'send',
                        prompt: 'Can you summarize the key points from my sources?',
                    },
                },
                {
                    icon: Layers,
                    title: 'Compare',
                    action: {
                        type: 'send',
                        prompt: 'Compare and contrast the main themes across my sources.',
                    },
                },
                {
                    icon: Lightbulb,
                    title: 'Find insights',
                    action: {
                        type: 'send',
                        prompt: 'What are the most important insights from my sources?',
                    },
                },
            ]
        }

        // ── Empty State ──────────────────────────────────────────
        let emptyState: EmptyState

        if (docCount === 0) {
            emptyState = {
                heading: 'Get started with Leepi',
                description:
                    'Upload sources — documents, images, audio, or video. Ask questions here, or try Studio for reports and flashcards.',
            }
        } else if (docCount <= 3) {
            emptyState = {
                heading: 'How can I help you today?',
                description:
                    "Ask me anything about your sources. Upload more files — documents, audio, video, or images — for better answers with citations.",
            }
        } else {
            emptyState = {
                heading: 'How can I help you today?',
                description:
                    "Ask me anything about your sources. I'll search and provide answers with citations.",
            }
        }

        return { placeholder, suggestions, emptyState, docCount }
    }, [documents, selectedDocumentIds, isAuthenticated, hasMessages])
}
