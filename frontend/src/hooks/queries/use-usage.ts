/**
 * TanStack Query hooks for the Usage tab — quota, trend, popular documents.
 *
 * Consumes existing backend endpoints:
 * - GET /billing/quota (org-scoped usage limits)
 * - GET /analytics/usage/daily (daily trend data)
 * - GET /analytics/documents/popular (most queried sources)
 */

import { useQuery } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'

// ─── Types ───

export interface UsageQuota {
    orgId: string
    monthlyTokenLimit: number
    tokensUsedThisPeriod: number
    tokensRemaining: number
    tokensPercentageUsed: number
    maxDocuments: number
    documentsCount: number
    documentsRemaining: number
    documentsPercentageUsed: number
    storageLimitBytes: number
    storageUsedBytes: number
    storageRemainingBytes: number
    storagePercentageUsed: number
    dailyQueryLimit: number
    queriesToday: number
    queriesRemainingToday: number
    features: Record<string, boolean>
    periodStart: string
    periodEnd: string
    tier?: string
}

export interface DailyUsage {
    date: string
    totalQueries: number
    totalTokens: number
}

export interface PopularDocument {
    documentId: string
    title: string
    queryCount: number
}

// ─── Hooks ───

/**
 * Fetches the current org's usage quota — documents, storage, queries, tokens.
 *
 * @returns Query result with UsageQuota data
 */
export function useUsageQuota() {
    return useQuery<UsageQuota>({
        queryKey: queryKeys.usage.quota(),
        queryFn: async () => {
            const response = await api.get('/billing/quota')
            return response.data
        },
    })
}

/**
 * Fetches daily usage trend data for the current org.
 *
 * @param periodDays - Number of days to look back (default 30)
 * @param enabled - Whether the query should execute (default true)
 * @returns Query result with array of DailyUsage data points
 */
export function useUsageTrend(periodDays = 30, enabled = true) {
    return useQuery<DailyUsage[]>({
        queryKey: queryKeys.usage.trend(periodDays),
        queryFn: async () => {
            const response = await api.get('/analytics/usage/daily', {
                params: { period_days: periodDays },
            })
            return response.data
        },
        enabled,
    })
}

/**
 * Fetches the most queried documents in the current org.
 *
 * @param limit - Maximum number of documents to return (default 5)
 * @param enabled - Whether the query should execute (default true)
 * @returns Query result with array of PopularDocument items
 */
export function usePopularDocuments(limit = 5, enabled = true) {
    return useQuery<PopularDocument[]>({
        queryKey: queryKeys.usage.popularDocs(limit),
        queryFn: async () => {
            const response = await api.get('/analytics/documents/popular', {
                params: { limit },
            })
            return response.data
        },
        enabled,
    })
}
