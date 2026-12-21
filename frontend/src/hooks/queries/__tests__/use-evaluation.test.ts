import { renderHook, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { useEvaluationRuns, useEvaluationMetrics, useStartEvaluation } from '../use-evaluation'
import api from '@/lib/api'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
    },
}))

const mockApi = vi.mocked(api)

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: {
            queries: { retry: false, gcTime: 0 },
            mutations: { retry: false },
        },
    })
    return function Wrapper({ children }: { children: React.ReactNode }) {
        return createElement(QueryClientProvider, { client: queryClient }, children)
    }
}

describe('useEvaluationRuns', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches evaluation runs on mount', async () => {
        const mockRuns = {
            items: [
                { id: '1', name: 'Run 1', status: 'completed', sampleSize: 10 },
                { id: '2', name: 'Run 2', status: 'running', sampleSize: 5 },
            ],
        }
        mockApi.get.mockResolvedValueOnce({ data: mockRuns })

        const { result } = renderHook(() => useEvaluationRuns(), {
            wrapper: createWrapper(),
        })

        expect(result.current.isLoading).toBe(true)

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toEqual(mockRuns.items)
        expect(mockApi.get).toHaveBeenCalledWith('/evaluation/runs', {
            params: { page: 1 },
        })
    })

    it('passes page parameter', async () => {
        mockApi.get.mockResolvedValueOnce({ data: { items: [] } })

        const { result } = renderHook(() => useEvaluationRuns(3), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(mockApi.get).toHaveBeenCalledWith('/evaluation/runs', {
            params: { page: 3 },
        })
    })

    it('does not fetch when enabled is false', async () => {
        const { result } = renderHook(
            () => useEvaluationRuns(1, false),
            { wrapper: createWrapper() }
        )

        // Should never start loading
        expect(result.current.isLoading).toBe(false)
        expect(result.current.fetchStatus).toBe('idle')
        expect(mockApi.get).not.toHaveBeenCalled()
    })

    it('handles API error', async () => {
        mockApi.get.mockRejectedValueOnce(new Error('Network error'))

        const { result } = renderHook(() => useEvaluationRuns(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isError).toBe(true)
        })

        expect(result.current.error).toBeInstanceOf(Error)
    })
})

describe('useEvaluationMetrics', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('fetches latest metrics on mount', async () => {
        const mockMetrics = {
            current: {
                faithfulness: 0.85,
                answerRelevancy: 0.90,
                contextPrecision: 0.75,
                contextRecall: 0.80,
            },
            previous: null,
            lastEvaluationAt: '2026-02-01T00:00:00Z',
            totalEvaluations: 5,
        }
        mockApi.get.mockResolvedValueOnce({ data: mockMetrics })

        const { result } = renderHook(() => useEvaluationMetrics(), {
            wrapper: createWrapper(),
        })

        await waitFor(() => {
            expect(result.current.isLoading).toBe(false)
        })

        expect(result.current.data).toEqual(mockMetrics)
        expect(mockApi.get).toHaveBeenCalledWith('/evaluation/metrics/latest')
    })

    it('does not fetch when enabled is false', async () => {
        const { result } = renderHook(
            () => useEvaluationMetrics(false),
            { wrapper: createWrapper() }
        )

        expect(result.current.fetchStatus).toBe('idle')
        expect(mockApi.get).not.toHaveBeenCalled()
    })
})

describe('useStartEvaluation', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('posts evaluation and returns data', async () => {
        const mockResponse = { id: 'new-run-1', status: 'pending' }
        mockApi.post.mockResolvedValueOnce({ data: mockResponse })

        const { result } = renderHook(() => useStartEvaluation(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ name: 'Test Run', sampleSize: 10 })

        await waitFor(() => {
            expect(result.current.isSuccess).toBe(true)
        })

        expect(mockApi.post).toHaveBeenCalledWith('/evaluation/runs', {
            name: 'Test Run',
            sample_size: 10,
        })
    })

    it('handles mutation error', async () => {
        mockApi.post.mockRejectedValueOnce(new Error('Server error'))

        const { result } = renderHook(() => useStartEvaluation(), {
            wrapper: createWrapper(),
        })

        result.current.mutate({ name: 'Failing Run', sampleSize: 5 })

        await waitFor(() => {
            expect(result.current.isError).toBe(true)
        })

        expect(result.current.error).toBeInstanceOf(Error)
    })
})
