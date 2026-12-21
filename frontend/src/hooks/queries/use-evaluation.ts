/**
 * TanStack Query hooks for the evaluation domain.
 *
 * Replaces evaluation-store.ts server state with declarative queries and mutations.
 * Provides automatic caching, background refetch, and request deduplication.
 */
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'

// ── Types ──────────────────────────────────────────────────────────────────────

export interface RagasMetrics {
    faithfulness: number | null
    answerRelevancy: number | null
    contextPrecision: number | null
    contextRecall: number | null
}

export interface EvaluationRun {
    id: string
    name: string | null
    status: 'pending' | 'running' | 'completed' | 'failed'
    sampleSize: number
    gitCommit: string | null
    createdAt: string
    avgFaithfulness: number | null
    avgAnswerRelevancy: number | null
    avgContextPrecision: number | null
    avgContextRecall: number | null
}

export interface EvaluationMetrics {
    current: RagasMetrics
    previous: RagasMetrics | null
    lastEvaluationAt: string | null
    totalEvaluations: number
}

// ── Queries ────────────────────────────────────────────────────────────────────

/**
 * Fetches paginated evaluation runs.
 *
 * @param page - Page number (default: 1)
 * @param enabled - Whether the query should execute (default: true)
 * @returns Query result with `data` as the array of EvaluationRun items
 */
export function useEvaluationRuns(page: number = 1, enabled: boolean = true) {
    return useQuery({
        queryKey: [...queryKeys.evaluation.all, 'runs', page],
        queryFn: async () => {
            const response = await api.get('/evaluation/runs', {
                params: { page },
            })
            return response.data.items as EvaluationRun[]
        },
        enabled,
    })
}

/**
 * Fetches the latest RAGAS evaluation metrics.
 *
 * @param enabled - Whether the query should execute (default: true)
 * @returns Query result with `data` as the EvaluationMetrics object
 */
export function useEvaluationMetrics(enabled: boolean = true) {
    return useQuery({
        queryKey: [...queryKeys.evaluation.all, 'metrics'],
        queryFn: async () => {
            const response = await api.get('/evaluation/metrics/latest')
            return response.data as EvaluationMetrics
        },
        enabled,
    })
}

// ── Mutations ──────────────────────────────────────────────────────────────────

/**
 * Starts a new evaluation run.
 *
 * On success, invalidates the evaluation runs query to refetch the updated list.
 *
 * @returns Mutation object with `mutate({ name, sampleSize })` function
 */
export function useStartEvaluation() {
    const queryClient = useQueryClient()

    return useMutation({
        mutationFn: async ({ name, sampleSize }: { name: string; sampleSize: number }) => {
            const response = await api.post('/evaluation/runs', {
                name,
                sample_size: sampleSize,
            })
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.evaluation.all })
        },
    })
}
