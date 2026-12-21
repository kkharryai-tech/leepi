import { render, screen, act } from '@testing-library/react'
import { vi, describe, it, expect, beforeEach } from 'vitest'

// --- Mocks (all inline in vi.mock factories due to hoisting) ---

vi.mock('@/lib/api', () => {
    const mockSilentRefresh = vi.fn(() => new Promise<boolean>((resolve, reject) => {
        // @ts-ignore - accessing outer scope via globalThis
        globalThis.__silentRefreshResolve = resolve
        globalThis.__silentRefreshReject = reject
    }))
    const mockGet = vi.fn(() => Promise.resolve({ data: {} }))
    return {
        default: { get: mockGet },
        apiClient: { silentRefresh: mockSilentRefresh },
    }
})

const mockReplace = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ replace: mockReplace }),
    usePathname: () => '/chat',
}))

vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

vi.mock('@/components/layouts/PageShell', () => ({
    PageShell: ({ children }: { children: React.ReactNode }) => (
        <div data-testid="page-shell">{children}</div>
    ),
}))

// Track auth state via globalThis (vi.mock hoisting)
const mockLogin = vi.fn()
vi.mock('@/stores/auth-store', () => {
    const useAuth: any = (selector: any) => {
        const state = { isAuthenticated: (globalThis as any).__mockIsAuthenticated ?? true }
        return selector ? selector(state) : state
    }
    useAuth.persist = {
        hasHydrated: () => true,
        onFinishHydration: () => () => {},
    }
    useAuth.getState = () => ({
        isAuthenticated: (globalThis as any).__mockIsAuthenticated ?? true,
        login: (globalThis as any).__mockLogin ?? (() => {}),
    })
    return { useAuth }
})

import ProtectedLayout from '../layout'
import { apiClient } from '@/lib/api'

describe('ProtectedLayout', () => {
    beforeEach(() => {
        vi.clearAllMocks();
        (globalThis as any).__mockIsAuthenticated = true;
        (globalThis as any).__mockLogin = mockLogin
    })

    it('should not render children until silentRefresh completes', () => {
        render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        // silentRefresh was called but hasn't resolved yet
        expect(apiClient.silentRefresh).toHaveBeenCalledTimes(1)

        // Children should NOT be rendered yet
        expect(screen.queryByTestId('child-content')).toBeNull()
        expect(screen.queryByTestId('page-shell')).toBeNull()
    })

    it('should render children after silentRefresh resolves successfully', async () => {
        render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        // Resolve the silentRefresh promise
        await act(async () => {
            (globalThis as any).__silentRefreshResolve(true)
        })

        expect(screen.getByTestId('child-content')).toBeDefined()
        expect(screen.getByTestId('page-shell')).toBeDefined()
    })

    it('should render children after silentRefresh rejects (fail-open)', async () => {
        render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        // Reject the silentRefresh promise
        await act(async () => {
            try {
                (globalThis as any).__silentRefreshReject(new Error('Network error'))
            } catch {
                // Expected — silentRefresh rejection is handled by .finally()
            }
        })

        // Should still render (fail-open)
        expect(screen.getByTestId('child-content')).toBeDefined()
        expect(screen.getByTestId('page-shell')).toBeDefined()
    })

    it('should show blank bg-background div while authReady is false', () => {
        const { container } = render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        const blankDiv = container.querySelector('.bg-background')
        expect(blankDiv).not.toBeNull()
        expect(screen.queryByTestId('child-content')).toBeNull()
    })

    it('should redirect only after authReady is true and still not authenticated', async () => {
        (globalThis as any).__mockIsAuthenticated = false

        render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        // Before silentRefresh completes, should NOT redirect
        expect(mockReplace).not.toHaveBeenCalled()

        // Resolve silentRefresh (but isAuthenticated is still false)
        await act(async () => {
            (globalThis as any).__silentRefreshResolve(false)
        })

        // NOW should redirect
        expect(mockReplace).toHaveBeenCalledWith('/login?redirect=%2Fchat')
    })

    it('should call silentRefresh even when isAuthenticated is false', () => {
        (globalThis as any).__mockIsAuthenticated = false

        render(
            <ProtectedLayout>
                <div data-testid="child-content">Hello</div>
            </ProtectedLayout>
        )

        // silentRefresh should still be called — it might restore the session
        expect(apiClient.silentRefresh).toHaveBeenCalledTimes(1)
    })
})
