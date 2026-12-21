/**
 * Extended Chat types matching backend API schemas
 * Auto-transformed from snake_case to camelCase by api-transformer.ts
 *
 * Backend schemas: backend/app/business/chat/schemas.py
 */

// ============================================================================
// Session Types (matches backend SessionResponse)
// ============================================================================

export interface ChatSessionFull {
    id: string
    title: string | null
    documentIds: string[]
    collectionIds: string[]
    status: 'active' | 'archived'
    messageCount: number
    totalTokensUsed: number
    isPinned: boolean
    expiresAt: string | null
    createdAt: string | null
    updatedAt: string | null
}

// ============================================================================
// Citation Types (matches backend Citation schema)
// ============================================================================

export interface ChatCitation {
    documentId: string
    documentName: string | null
    chunkId: string | null
    pageNumber: number | null
    text: string
    relevanceScore: number | null
}

// ============================================================================
// Message Types (matches backend MessageResponse)
// ============================================================================

export interface ChatMessageFull {
    id: string
    sessionId: string
    role: 'user' | 'assistant' | 'system'
    content: string
    citations: ChatCitation[]
    confidenceScore: number | null
    reasoning: string | null
    suggestedQuestions: string[]
    status: string
    tokensUsed: number
    feedbackRating: number | null
    createdAt: string | null
}