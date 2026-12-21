import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { useChat } from './chat-store'
import { identifyUser, resetAnalytics } from '@/lib/analytics'
import { setSentryUser, clearSentryUser } from '@/lib/sentry'

interface User {
    id: string
    name: string
    email: string
    orgId: string
    is_superuser?: boolean
}

interface AuthState {
    user: User | null
    isAuthenticated: boolean
    login: (user: User) => void
    logout: () => void
}

/**
 * Auth store — persists user profile and authentication state.
 *
 * The JWT access token is delivered via httpOnly cookie (not stored in JS).
 * Only the user object and isAuthenticated flag are kept in localStorage
 * for UI rendering and auth guard checks.
 */
export const useAuth = create<AuthState>()(
    persist(
        (set) => ({
            user: null,
            isAuthenticated: false,
            login: (user) => {
                set({ user, isAuthenticated: true })
                identifyUser(user.id, { email: user.email, orgId: user.orgId, name: user.name })
                setSentryUser(user.id, user.orgId)
            },
            logout: () => {
                resetAnalytics()
                clearSentryUser()
                // Best-effort backend logout to invalidate server-side refresh token
                import('@/lib/api').then(({ default: api }) => {
                    api.post('/auth/logout').catch(() => { /* user is leaving anyway */ })
                }).catch(() => { /* ignore import failure */ })
                set({ user: null, isAuthenticated: false })
                useChat.getState().clearAll()
            },
        }),
        {
            name: 'auth-storage',
        }
    )
)
