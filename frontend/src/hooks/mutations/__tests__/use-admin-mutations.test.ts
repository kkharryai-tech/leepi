import { renderHook, waitFor, act } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'
import { useChangeTierMutation } from '../use-admin-mutations'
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
            mutations: { retry: false },
        },
    })
    return function Wrapper({ children }: { children: React.ReactNode }) {
        return createElement(QueryClientProvider, { client: queryClient }, children)
    }
}

beforeEach(() => {
    vi.clearAllMocks()
})

describe('useChangeTierMutation', () => {
    const mockResult = {
        orgId: 'org-123',
        orgName: 'Test Org',
        oldTier: 'free',
        newTier: 'starter',
        changed: true,
    }

    it('should call PATCH with correct params', async () => {
        mockApi.patch.mockResolvedValueOnce({ data: mockResult })

        const { result } = renderHook(() => useChangeTierMutation(), {
            wrapper: createWrapper(),
        })

        await act(async () => {
            result.current.mutate({ orgId: 'org-123', tier: 'starter' })
        })

        await waitFor(() => expect(result.current.isSuccess).toBe(true))

        expect(mockApi.patch).toHaveBeenCalledWith('/admin/orgs/org-123/tier', {
            tier: 'starter',
        })
        expect(result.current.data).toEqual(mockResult)
    })

    it('should handle API errors', async () => {
        mockApi.patch.mockRejectedValueOnce(new Error('Forbidden'))

        const { result } = renderHook(() => useChangeTierMutation(), {
            wrapper: createWrapper(),
        })

        await act(async () => {
            result.current.mutate({ orgId: 'org-123', tier: 'pro' })
        })

        await waitFor(() => expect(result.current.isError).toBe(true))
        expect(result.current.error?.message).toBe('Forbidden')
    })
})
