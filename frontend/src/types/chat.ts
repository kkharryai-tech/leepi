import { SourceAttribution } from './citations'

export interface Message {
    id: string
    role: 'user' | 'assistant' | 'system'
    content: string
    createdAt?: string
    sources?: SourceAttribution[]
    confidenceScore?: number
    tokensUsed?: number
    suggestedQuestions?: string[]
    feedbackRating?: number | null
    metadataJson?: {
        model?: string
        latencyMs?: number
        strategy?: string
        hasWebResults?: boolean
    }
    structuredSections?: Array<{
        id: string
        type: string
        title: string
        order: number
        data: Record<string, unknown>
    }>
}

export interface Session {
    id: string
    title: string
    createdAt: string
    updatedAt: string
}

export interface ChatState {
    sessions: Session[]
    currentSessionId: string | null
    messages: Message[]
    isStreaming: boolean
    isLoading: boolean
    error: string | null
    selectedDocumentIds: string[]
    webSearchEnabled: boolean
}
