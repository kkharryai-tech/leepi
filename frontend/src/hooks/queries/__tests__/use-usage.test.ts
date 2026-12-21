import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { useUsageQuota, useUsageTrend, usePopularDocuments } from '../use-usage'
import type { UsageQuota, DailyUsage, PopularDocument } from '../use-usage'

vi.mock('@/lib/api', () => ({
    default: { get: vi.fn() },
}))

import api from '@/lib/api'
const mockGet = vi.mocked(api.get)

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
    })
    return ({ children }: { children: React.ReactNode }) =>
        createElement(QueryClientProvider, { client: queryClient }, children)
}

const mockQuota: UsageQuota = {
    orgId: 'org-1',
    monthlyTokenLimit: 100000,
    tokensUsedThisPeriod: 45000,
    tokensRemaining: 55000,
    tokensPercentageUsed: 45,
    maxDocuments: 10,
    documentsCount: 3,
    documentsRemaining: 7,
    documentsPercentageUsed: 30,
    storageLimitBytes: 52428800,
    storageUsedBytes: 15728640,
    storageRemainingBytes: 36700160,
    storagePercentageUsed: 30,
    dailyQueryLimit: 10,
    queriesToday: 4,
    queriesRemainingToday: 6,
    features: { apiAccess: false, connectors: false, sharing: false },
    periodStart: '2026-02-01',
    periodEnd: '2026-02-28',
    tier: 'free',
}

const mockTrend: DailyUsage[] = [
    { date: '2026-02-25', totalQueries: 5, totalTokens: 1200 },
    { date: '2026-02-26', totalQueries: 8, totalTokens: 2400 },
]

const mockPopularDocs: PopularDocument[] = [
    { documentId: 'doc-1', title: 'Medical Report', queryCount: 15 },
    { documentId: 'doc-2', title: 'Invoice', queryCount: 8 },
]

describe('useUsageQuota', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches quota data from /billing/quota', async () => {
        mockGet.mockResolvedValueOnce({ data: mockQuota })

        const { result } = renderHook(() => useUsageQuota(), { wrapper: createWrapper() })

        await waitFor(() => expect(result.current.isSuccess).toBe(true))

        expect(mockGet).toHaveBeenCalledWith('/billing/quota')
        expect(result.current.data?.documentsCount).toBe(3)
        expect(result.current.data?.maxDocuments).toBe(10)
        expect(result.current.data?.tier).toBe('free')
    })

    it('handles API error gracefully', async () => {
        mockGet.mockRejectedValueOnce(new Error('Network error'))

        const { result } = renderHook(() => useUsageQuota(), { wrapper: createWrapper() })

        await waitFor(() => expect(result.current.isError).toBe(true))
        expect(result.current.error?.message).toBe('Network error')
    })
})

describe('useUsageTrend', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches daily usage with period_days param', async () => {
        mockGet.mockResolvedValueOnce({ data: mockTrend })

        const { result } = renderHook(() => useUsageTrend(30), { wrapper: createWrapper() })

        await waitFor(() => expect(result.current.isSuccess).toBe(true))

        expect(mockGet).toHaveBeenCalledWith('/analytics/usage/daily', {
            params: { period_days: 30 },
        })
        expect(result.current.data).toHaveLength(2)
    })

    it('does not fetch when disabled', () => {
        renderHook(() => useUsageTrend(30, false), { wrapper: createWrapper() })

        expect(mockGet).not.toHaveBeenCalled()
    })
})

describe('usePopularDocuments', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches popular docs with limit param', async () => {
        mockGet.mockResolvedValueOnce({ data: mockPopularDocs })

        const { result } = renderHook(() => usePopularDocuments(5), { wrapper: createWrapper() })

        await waitFor(() => expect(result.current.isSuccess).toBe(true))

        expect(mockGet).toHaveBeenCalledWith('/analytics/documents/popular', {
            params: { limit: 5 },
        })
        expect(result.current.data?.[0].title).toBe('Medical Report')
    })

    it('does not fetch when disabled', () => {
        renderHook(() => usePopularDocuments(5, false), { wrapper: createWrapper() })

        expect(mockGet).not.toHaveBeenCalled()
    })
})
