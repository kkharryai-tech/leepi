import { vi, describe, it, expect, beforeEach, afterEach } from 'vitest'
import axios from 'axios'

// Mock dependencies before importing ApiClient
vi.mock('sonner', () => ({ toast: { error: vi.fn(), warning: vi.fn() } }))
vi.mock('@/stores/auth-store', () => {
    const useAuth: any = () => ({ isAuthenticated: true })
    useAuth.getState = () => ({
        isAuthenticated: true,
        user: { id: 'u1', orgId: 'o1' },
        logout: vi.fn(),
    })
    return { useAuth }
})
vi.mock('./api-transformer', () => ({
    transformResponseKeys: (data: any) => data,
    transformRequestKeys: (data: any) => data,
}))
vi.mock('./logger', () => ({
    logger: { apiCall: vi.fn(), warn: vi.fn(), captureApiError: vi.fn() },
}))

import { ApiClient } from '../api-client'

describe('ApiClient', () => {
    let client: ApiClient
    let consoleWarnSpy: ReturnType<typeof vi.spyOn>

    beforeEach(() => {
        vi.useFakeTimers()
        consoleWarnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
        client = new ApiClient({ baseURL: '/api/v1', withCredentials: true })
    })

    afterEach(() => {
        vi.useRealTimers()
        consoleWarnSpy.mockRestore()
    })

    describe('A2: silentRefresh coordinates with _isRefreshing semaphore', () => {
        it('should set _isRefreshing=true during silentRefresh', async () => {
            // Mock the POST to /auth/refresh to return after a delay
            const postSpy = vi.spyOn(client.axiosInstance, 'post').mockResolvedValueOnce({
                data: { expiresIn: 1800 },
            })

            const refreshPromise = client.silentRefresh()

            // Access private field via any cast
            expect((client as any)._isRefreshing).toBe(true)

            await refreshPromise

            expect((client as any)._isRefreshing).toBe(false)
            postSpy.mockRestore()
        })

        it('should queue reactive 401 subscribers when silentRefresh is in-flight', async () => {
            let resolveRefresh: (value: any) => void
            const postSpy = vi.spyOn(client.axiosInstance, 'post').mockImplementation(
                () => new Promise(resolve => { resolveRefresh = resolve })
            )

            // Start silentRefresh (sets _isRefreshing=true)
            const refreshPromise = client.silentRefresh()

            // Simulate a reactive 401 handler trying to queue
            expect((client as any)._isRefreshing).toBe(true)
            const subscriberPromise = new Promise<boolean>((resolve) => {
                (client as any)._refreshSubscribers.push(resolve)
            })

            // Resolve the refresh
            resolveRefresh!({ data: { expiresIn: 1800 } })
            await refreshPromise

            // All subscribers should have been notified
            expect((client as any)._refreshSubscribers.length).toBe(0)

            postSpy.mockRestore()
        })

        it('should not start duplicate refresh when silentRefresh already running', async () => {
            let resolveRefresh: (value: any) => void
            const postSpy = vi.spyOn(client.axiosInstance, 'post').mockImplementation(
                () => new Promise(resolve => { resolveRefresh = resolve })
            )

            // Start first silentRefresh
            const promise1 = client.silentRefresh()

            // Start second silentRefresh while first is in-flight
            const promise2 = client.silentRefresh()

            // Only 1 POST call should have been made
            expect(postSpy).toHaveBeenCalledTimes(1)

            // Resolve
            resolveRefresh!({ data: { expiresIn: 1800 } })
            await promise1
            await promise2

            postSpy.mockRestore()
        })
    })

    describe('A3: reschedule proactive refresh on failure', () => {
        it('should schedule retry after 30s when silentRefresh fails', async () => {
            const postSpy = vi.spyOn(client.axiosInstance, 'post').mockRejectedValueOnce(
                new Error('Network error')
            )

            await client.silentRefresh()

            // Should have scheduled a retry timer
            expect((client as any)._refreshTimer).not.toBeNull()

            postSpy.mockRestore()
        })

        it('should cap retries at 3 before giving up', async () => {
            const postSpy = vi.spyOn(client.axiosInstance, 'post').mockRejectedValue(
                new Error('Network error')
            )

            // First call
            await client.silentRefresh()
            expect((client as any)._silentRefreshRetries).toBe(1)

            // Advance timer and trigger retry
            vi.advanceTimersByTime(30000)
            await vi.runAllTimersAsync()

            // After 3 retries, should stop
            expect((client as any)._silentRefreshRetries).toBeLessThanOrEqual(3)

            postSpy.mockRestore()
        })

        it('should reset retry count on successful refresh', async () => {
            const postSpy = vi.spyOn(client.axiosInstance, 'post')
                .mockRejectedValueOnce(new Error('fail'))
                .mockResolvedValueOnce({ data: { expiresIn: 1800 } })

            // Fail first
            await client.silentRefresh()
            expect((client as any)._silentRefreshRetries).toBe(1)

            // Succeed second
            await client.silentRefresh()
            expect((client as any)._silentRefreshRetries).toBe(0)

            postSpy.mockRestore()
        })
    })

    describe('A4: console.warn logging for refresh failures', () => {
        it('should log warning with status and message when silentRefresh fails', async () => {
            const error = { response: { status: 401 }, message: 'Token expired' }
            vi.spyOn(client.axiosInstance, 'post').mockRejectedValueOnce(error)

            await client.silentRefresh()

            expect(consoleWarnSpy).toHaveBeenCalledWith(
                expect.stringContaining('[ApiClient] silentRefresh failed'),
                expect.anything()
            )
        })

        it('should log warning when reactive refresh fails', async () => {
            const error = { response: { status: 401 }, message: 'Token expired' }
            vi.spyOn(client.axiosInstance, 'post').mockRejectedValue(error)

            // Call attemptRefreshWithRetry — need to advance fake timers for the 1s retry delay
            const resultPromise = (client as any).attemptRefreshWithRetry()
            // Advance past the 1s delay between attempts
            await vi.advanceTimersByTimeAsync(1100)
            const result = await resultPromise

            expect(result).toBe(false)
            expect(consoleWarnSpy).toHaveBeenCalledWith(
                expect.stringContaining('[ApiClient] reactive refresh failed'),
                expect.anything()
            )
        })
    })
})
