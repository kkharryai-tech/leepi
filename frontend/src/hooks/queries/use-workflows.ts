/**
 * TanStack Query hooks for workflow data — verticals listing, quota,
 * execution history, and saved custom workflows.
 *
 * Execution/polling state stays in workflow-store.ts (complex side effects).
 */

import { useQuery, useInfiniteQuery } from '@tanstack/react-query'
import { queryKeys } from '@/lib/query-keys'
import {
    workflowApi,
    type VerticalWithWorkflows,
    type QuotaResponse,
    type WorkflowExecution,
} from '@/lib/workflow-api'

/**
 * Fetches available workflow verticals and their workflows.
 *
 * @param verticalFilter - Optional vertical name to filter by
 * @returns Query result with VerticalWithWorkflows[]
 */
export function useWorkflowVerticalsQuery(verticalFilter?: string) {
    return useQuery<VerticalWithWorkflows[]>({
        queryKey: [...queryKeys.workflows.templates(), verticalFilter] as const,
        queryFn: async () => {
            const data = await workflowApi.listWorkflows(verticalFilter)
            return Object.entries(data).map(
                ([vertical, workflows]) => ({ vertical, workflows })
            )
        },
    })
}

/**
 * Fetches workflow execution quota for the current org.
 *
 * @returns Query result with QuotaResponse
 */
export function useWorkflowQuotaQuery() {
    return useQuery<QuotaResponse>({
        queryKey: queryKeys.workflows.quota(),
        queryFn: () => workflowApi.getQuota(),
        retry: false, // Quota is non-critical
    })
}

/**
 * Fetches workflow execution history (paginated).
 *
 * @param page - Page number (1-indexed)
 * @returns Query result with { items, total }
 */
export function useWorkflowExecutionsQuery(page = 1) {
    return useQuery<{ items: WorkflowExecution[]; total: number }>({
        queryKey: [...queryKeys.workflows.executions(), page] as const,
        queryFn: () => workflowApi.listExecutions(page),
    })
}

/**
 * Fetches saved custom workflows with infinite "Load More" pagination.
 *
 * @returns InfiniteQuery result with paginated custom workflows
 */
export function useSavedWorkflowsQuery() {
    return useInfiniteQuery({
        queryKey: queryKeys.workflows.custom(),
        queryFn: async ({ pageParam = 1 }) => {
            return workflowApi.listCustomWorkflows(pageParam, 5, undefined, true)
        },
        getNextPageParam: (lastPage, allPages) => {
            const loaded = allPages.flatMap(p => p.items || []).length
            return loaded < (lastPage.total || 0) ? allPages.length + 1 : undefined
        },
        initialPageParam: 1,
    })
}
