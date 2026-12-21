import { renderHook, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { useOrgLimitsQuery } from '../use-admin'
import api from '@/lib/api'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
        patch: vi.fn(),
        delete: vi.fn(),
    },
}))

const mockApi = vi.mocked(api)

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: {
            queries: { retry: false, gcTime: 0 },
        },
    })
    return function Wrapper({ children }: { children: React.ReactNode }) {
        return createElement(QueryClientProvider, { client: queryClient }, children)
    }
}

beforeEach(() => {
    vi.clearAllMocks()
})

describe('useOrgLimitsQuery', () => {
    const mockLimits = {
        orgId: 'org-123',
        orgName: 'Test Org',
        tier: 'free',
        quotas: {
            max_documents: 10,
            storage_limit_bytes: 52428800,
            daily_query_limit: 10,
        },
        features: {
            api_access: false,
            connectors: false,
            sharing: false,
        },
    }

    it('should fetch org limits when orgId is provided', async () => {
        mockApi.get.mockResolvedValueOnce({ data: mockLimits })

        const { result } = renderHook(() => useOrgLimitsQuery('org-123'), {
            wrapper: createWrapper(),
        })

        await waitFor(() => expect(result.current.isSuccess).toBe(true))

        expect(result.current.data).toEqual(mockLimits)
        expect(mockApi.get).toHaveBeenCalledWith('/admin/orgs/org-123/limits')
    })

    it('should not fetch when orgId is undefined', () => {
        renderHook(() => useOrgLimitsQuery(undefined), {
            wrapper: createWrapper(),
        })

        expect(mockApi.get).not.toHaveBeenCalled()
    })

    it('should handle API errors', async () => {
        mockApi.get.mockRejectedValueOnce(new Error('Forbidden'))

        const { result } = renderHook(() => useOrgLimitsQuery('org-123'), {
            wrapper: createWrapper(),
        })

        await waitFor(() => expect(result.current.isError).toBe(true))
        expect(result.current.error?.message).toBe('Forbidden')
    })
})
