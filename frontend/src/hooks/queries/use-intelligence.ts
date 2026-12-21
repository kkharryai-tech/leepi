/**
 * TanStack Query hooks for intelligence data — RAG config, prompts, entities,
 * classification, form fields, clause library.
 *
 * Replaces all server state from the old intelligence-store.ts Zustand store.
 */

import { useQuery } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'

// ─── Types (moved from intelligence-store.ts) ───

export interface RAGConfig {
    defaultTopK: number
    rerankEnabled: boolean
    minRelevanceScore: number
    defaultModel: string
    defaultTemperature: number
    defaultMaxTokens: number
    defaultStrategy: string
    hallucinationCheckEnabled: boolean
    relevanceCheckEnabled: boolean
    toxicityCheckEnabled: boolean
    maxContextTokens: number
    includeMetadata: boolean
    queryExpansionEnabled: boolean
    queryExpansionUseLlm: boolean
    queryExpansionVariations: number
    dynamicKEnabled: boolean
    minK: number
    maxK: number
    defaultTemplateId?: string | null
}

export interface TemplateVariable {
    name: string
    description: string
    required: boolean
    default?: string | null
}

export interface PromptTemplate {
    id: string
    name: string
    description?: string | null
    systemPrompt: string
    userPromptTemplate: string
    templateType: string
    variables: TemplateVariable[]
    isDefault: boolean
    createdAt: string
    updatedAt?: string | null
}

export interface Entity {
    id: string
    entityType: string
    value: string
    normalizedValue?: string | null
    confidence: number
    context?: string | null
}

export interface RAGStats {
    totalQueries: number
    queriesToday: number
    successfulQueries: number
    failedQueries: number
    avgLatencyMs: number
    avgConfidenceScore: number
    totalTokensUsed: number
    estimatedCostUsd: number
}

export interface EntityStats {
    totalEntities: number
    byType: Record<string, number>
    documentsWithEntities: number
}

export interface CategoryScore {
    category: string
    confidence: number
}

export interface ClassificationResponse {
    documentId: string
    primaryCategory: string
    confidence: number
    allCategories: CategoryScore[]
    reasoning?: string
    classifierUsed: string
}

export interface FormField {
    id: string
    fieldName: string
    fieldValue: string
    fieldType: string
    confidence: number
    isVerified: boolean
}

export interface FormExtractionResponse {
    documentId: string
    fields: FormField[]
    templateMatched?: string
    extractionTimeMs: number
}

export interface SummarizationResult {
    document_id: string
    summary: string
    key_points: string[]
    summary_type: string
    word_count: number
}

export interface ContractAnalysisResult {
    document_id: string
    contract_type: string
    parties: string[]
    effective_date?: string
    expiration_date?: string
    obligations: Array<{ party: string; obligation: string; priority: string }>
    key_terms: Array<{ term_type: string; description: string; value?: string }>
    risks: Array<{ risk_type: string; description: string; severity: string; recommendation?: string }>
    summary: string
    deviations?: ClauseDeviation[]
    compliance_score?: number | null
    result_id?: string | null
}

export interface ClauseDeviation {
    clause_category: string
    expected: string
    found: string
    similarity: number
    severity: string
    guidance?: string | null
}

export interface ClauseTemplate {
    id: string
    name: string
    category: string
    standard_text: string
    industry: string
    risk_level_if_deviated: string
    guidance?: string | null
    is_required: boolean
    is_system_template: boolean
    created_at: string
}

export interface DocumentDiffResult {
    doc1Id: string
    doc2Id: string
    engineUsed: string
    totalChanges: number
    additions: number
    deletions: number
    modifications: number
    similarityScore: number
    diffContent: string
    changes: Array<Record<string, any>>
}

// ─── Query Hooks ───

/**
 * Fetches the RAG configuration.
 */
export function useRAGConfigQuery() {
    return useQuery<RAGConfig>({
        queryKey: queryKeys.intelligence.ragConfig(),
        queryFn: async () => {
            const response = await api.get('/rag/config/')
            return response.data
        },
    })
}

/**
 * Fetches all prompt templates.
 */
export function usePromptsQuery() {
    return useQuery<PromptTemplate[]>({
        queryKey: queryKeys.intelligence.prompts(),
        queryFn: async () => {
            const response = await api.get('/rag/templates/')
            return response.data
        },
    })
}

/**
 * Fetches cached classification for a specific document.
 * Returns null (not error) for 404 — expected when not yet classified.
 *
 * @param docId - Document ID (query disabled when empty)
 */
export function useClassificationQuery(docId: string | undefined) {
    return useQuery<ClassificationResponse | null>({
        queryKey: queryKeys.intelligence.classification(docId!),
        queryFn: async () => {
            try {
                const response = await api.get(`/intelligence/documents/${docId}/classification`)
                return response.data
            } catch (error: any) {
                if (error.response?.status === 404) return null
                throw error
            }
        },
        enabled: !!docId,
    })
}

/**
 * Fetches cached form fields for a specific document.
 * Returns null (not error) for 404 — expected when not yet extracted.
 *
 * @param docId - Document ID (query disabled when empty)
 */
export function useFormFieldsQuery(docId: string | undefined) {
    return useQuery<FormExtractionResponse | null>({
        queryKey: [...queryKeys.intelligence.all, 'formFields', docId] as const,
        queryFn: async () => {
            try {
                const response = await api.get(`/intelligence/documents/${docId}/forms/fields`)
                return { documentId: docId!, fields: response.data, extractionTimeMs: 0 }
            } catch (error: any) {
                if (error.response?.status === 404) return null
                throw error
            }
        },
        enabled: !!docId,
    })
}

/**
 * Searches entities by query string.
 * Returns empty array when query is falsy.
 *
 * @param query - Search query (disabled when empty)
 */
export function useEntitySearchQuery(query: string | undefined) {
    return useQuery<Entity[]>({
        queryKey: queryKeys.intelligence.entities({ query }),
        queryFn: async () => {
            const response = await api.get('/intelligence/entities/search', {
                params: { query },
            })
            return response.data
        },
        enabled: !!query?.trim(),
    })
}

/**
 * Fetches RAG stats and entity stats in parallel.
 */
export function useIntelligenceStatsQuery(enabled = true) {
    return useQuery<{ ragStats: RAGStats; entityStats: EntityStats }>({
        queryKey: queryKeys.intelligence.stats(),
        queryFn: async () => {
            const [ragRes, entityRes] = await Promise.all([
                api.get('/rag/stats/'),
                api.get('/intelligence/entities/statistics/'),
            ])
            return { ragStats: ragRes.data, entityStats: entityRes.data }
        },
        enabled,
    })
}

/**
 * Fetches clause library templates with optional filters.
 *
 * @param category - Optional category filter
 * @param industry - Optional industry filter
 */
export function useClauseLibraryQuery(category?: string, industry?: string) {
    return useQuery<ClauseTemplate[]>({
        queryKey: [...queryKeys.intelligence.all, 'clauseLibrary', category, industry] as const,
        queryFn: async () => {
            const params: Record<string, string> = {}
            if (category) params.category = category
            if (industry) params.industry = industry
            const response = await api.get('/intelligence/clause-library', { params })
            return response.data.clauses || []
        },
    })
}
