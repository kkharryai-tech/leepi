/**
 * TanStack Query mutation hooks for intelligence operations — RAG config,
 * prompts CRUD, classification, extraction, summarization, contract analysis,
 * diff, clause library.
 */

import { useMutation, useQueryClient } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'
import type {
    RAGConfig, PromptTemplate, ClassificationResponse,
    FormExtractionResponse, Entity, SummarizationResult,
    ContractAnalysisResult, DocumentDiffResult,
} from '@/hooks/queries/use-intelligence'

// ─── RAG Config ───

/** Updates the RAG configuration. Invalidates the config query on success. */
export function useUpdateRAGConfig() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (config: Partial<RAGConfig>) => {
            const response = await api.patch('/rag/config', config)
            return response.data as RAGConfig
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.ragConfig() })
        },
    })
}

// ─── Prompt Templates ───

/** Creates a new prompt template. */
export function useCreatePrompt() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (data: Partial<PromptTemplate>) => {
            await api.post('/rag/templates', data)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.prompts() })
        },
    })
}

/** Updates an existing prompt template. */
export function useUpdatePrompt() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ id, data }: { id: string; data: Partial<PromptTemplate> }) => {
            await api.patch(`/rag/templates/${id}`, data)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.prompts() })
        },
    })
}

/** Deletes a prompt template. */
export function useDeletePrompt() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (id: string) => {
            await api.delete(`/rag/templates/${id}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.prompts() })
        },
    })
}

// ─── Document Intelligence ───

/** Classifies a document. Invalidates classification query on success. */
export function useClassifyDocument() {
    const queryClient = useQueryClient()
    return useMutation<ClassificationResponse, Error, { documentId: string; classifier?: string }>({
        mutationFn: async ({ documentId, classifier = 'auto' }) => {
            const response = await api.post(`/intelligence/documents/${documentId}/classify`, null, {
                params: { classifier },
            })
            return response.data
        },
        onSuccess: (_data, { documentId }) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.classification(documentId) })
        },
    })
}

/** Extracts form fields from a document. Invalidates form fields query on success. */
export function useExtractFormFields() {
    const queryClient = useQueryClient()
    return useMutation<FormExtractionResponse, Error, { documentId: string; templateId?: string }>({
        mutationFn: async ({ documentId, templateId }) => {
            const response = await api.post(`/intelligence/documents/${documentId}/forms/extract`, null, {
                params: { template_id: templateId },
            })
            return response.data
        },
        onSuccess: (_data, { documentId }) => {
            queryClient.invalidateQueries({
                queryKey: [...queryKeys.intelligence.all, 'formFields', documentId],
            })
        },
    })
}

/** Extracts entities from a document. */
export function useExtractEntities() {
    const queryClient = useQueryClient()
    return useMutation<{ entities: Entity[] }, Error, string>({
        mutationFn: async (documentId: string) => {
            const response = await api.post('/intelligence/entities/extract', {
                documentId,
                extractor: 'auto',
            })
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.entities() })
        },
    })
}

// ─── Advanced Intelligence ───

/** Summarizes a document. Result available in mutation.data. */
export function useSummarizeDocument() {
    return useMutation<SummarizationResult, Error, { documentId: string; summaryType?: string }>({
        mutationFn: async ({ documentId, summaryType = 'brief' }) => {
            const response = await api.post('/intelligence/summarize', null, {
                params: { document_id: documentId, summary_type: summaryType },
            })
            return response.data
        },
    })
}

/** Analyzes a contract. Result available in mutation.data. */
export function useAnalyzeContract() {
    return useMutation<ContractAnalysisResult, Error, { documentId: string; includeDeviationCheck?: boolean }>({
        mutationFn: async ({ documentId, includeDeviationCheck = true }) => {
            const response = await api.post('/intelligence/analyze-contract', null, {
                params: { document_id: documentId, include_deviation_check: includeDeviationCheck },
            })
            return response.data
        },
    })
}

/** Compares two documents. Result available in mutation.data. */
export function useCompareDocuments() {
    return useMutation<DocumentDiffResult, Error, { doc1Id: string; doc2Id: string; engine?: string }>({
        mutationFn: async ({ doc1Id, doc2Id, engine = 'text' }) => {
            const response = await api.post('/intelligence/compare-documents', null, {
                params: { doc1_id: doc1Id, doc2_id: doc2Id, engine },
            })
            return response.data
        },
    })
}

// ─── Clause Library ───

/** Seeds industry clause templates. */
export function useSeedIndustryTemplates() {
    const queryClient = useQueryClient()
    return useMutation<{ seeded_count: number }, Error, string>({
        mutationFn: async (industry: string) => {
            const response = await api.post(`/intelligence/clause-library/seed/${industry}`)
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.all })
        },
    })
}

/** Seeds all clause templates. */
export function useSeedAllTemplates() {
    const queryClient = useQueryClient()
    return useMutation<{ total_seeded: number }, Error>({
        mutationFn: async () => {
            const response = await api.post('/intelligence/clause-library/seed-all')
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.all })
        },
    })
}

/** Deletes a clause template. */
export function useDeleteClauseTemplate() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (clauseId: string) => {
            await api.delete(`/intelligence/clause-library/${clauseId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.intelligence.all })
        },
    })
}
