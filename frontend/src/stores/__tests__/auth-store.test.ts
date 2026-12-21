/**
 * Tests for auth-store — login/logout state transitions, persistence, and chat store cleanup.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'

const mockClearAll = vi.fn()
vi.mock('@/stores/chat-store', () => ({
    useChat: {
        getState: () => ({ clearAll: mockClearAll }),
    },
}))

import { useAuth } from '../auth-store'

const testUser = {
    id: 'user-1',
    name: 'Test User',
    email: 'test@example.com',
    orgId: 'org-1',
    is_superuser: false,
}

describe('auth-store', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        useAuth.setState({ user: null, isAuthenticated: false })
    })

    it('should start with null user and isAuthenticated false', () => {
        const state = useAuth.getState()
        expect(state.user).toBeNull()
        expect(state.isAuthenticated).toBe(false)
    })

    it('should set user and isAuthenticated on login', () => {
        useAuth.getState().login(testUser)

        const state = useAuth.getState()
        expect(state.user).toEqual(testUser)
        expect(state.isAuthenticated).toBe(true)
    })

    it('should clear user and isAuthenticated on logout', () => {
        useAuth.getState().login(testUser)
        useAuth.getState().logout()

        const state = useAuth.getState()
        expect(state.user).toBeNull()
        expect(state.isAuthenticated).toBe(false)
    })

    it('should call chat store clearAll on logout', () => {
        useAuth.getState().login(testUser)
        useAuth.getState().logout()

        expect(mockClearAll).toHaveBeenCalledOnce()
    })

    it('should not call chat store clearAll on login', () => {
        useAuth.getState().login(testUser)
        expect(mockClearAll).not.toHaveBeenCalled()
    })

    it('should preserve user data fields correctly', () => {
        const superUser = { ...testUser, is_superuser: true }
        useAuth.getState().login(superUser)

        const state = useAuth.getState()
        expect(state.user?.id).toBe('user-1')
        expect(state.user?.email).toBe('test@example.com')
        expect(state.user?.orgId).toBe('org-1')
        expect(state.user?.is_superuser).toBe(true)
    })
})
