import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock next/navigation
const mockPush = vi.fn()
const mockGet = vi.fn().mockReturnValue(null)
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
    useSearchParams: () => ({ get: mockGet }),
}))

// Mock auth store
vi.mock('@/stores/auth-store', () => ({
    useAuth: vi.fn((selector) => {
        const state = { login: vi.fn(), isAuthenticated: false }
        return selector ? selector(state) : state
    }),
}))

// Mock API
vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
    },
}))

// Mock sonner
vi.mock('sonner', () => ({
    toast: { success: vi.fn(), error: vi.fn() },
}))

// Mock framer-motion
vi.mock('framer-motion', () => ({
    motion: {
        div: ({ children, ...props }: any) => <div {...props}>{children}</div>,
    },
    AnimatePresence: ({ children }: any) => children,
}))

import LoginPage from '../login/page'
import api from '@/lib/api'

describe('LoginPage', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockGet.mockReturnValue(null)
    })

    it('renders email and password fields', () => {
        render(<LoginPage />)
        expect(screen.getByLabelText(/email/i)).toBeInTheDocument()
        expect(screen.getByLabelText('Password')).toBeInTheDocument()
    })

    it('renders Google OAuth button', () => {
        render(<LoginPage />)
        expect(screen.getByRole('button', { name: /continue with google/i })).toBeInTheDocument()
    })

    it('renders "Or continue with email" divider', () => {
        render(<LoginPage />)
        expect(screen.getByText(/or continue with email/i)).toBeInTheDocument()
    })

    it('renders "Forgot password?" link', () => {
        render(<LoginPage />)
        expect(screen.getByText(/forgot password/i)).toBeInTheDocument()
    })

    it('renders sign up link', () => {
        render(<LoginPage />)
        expect(screen.getByText(/sign up/i)).toBeInTheDocument()
    })

    it('shows "Welcome back" for returning users', () => {
        render(<LoginPage />)
        expect(screen.getByText('Welcome back')).toBeInTheDocument()
    })

    it('shows "Account created" for new users', () => {
        mockGet.mockImplementation((key: string) => key === 'registered' ? 'true' : null)
        render(<LoginPage />)
        expect(screen.getByText('Account created')).toBeInTheDocument()
    })

    it('has password visibility toggle', () => {
        render(<LoginPage />)
        expect(screen.getByRole('button', { name: /show password/i })).toBeInTheDocument()
    })

    it('shows remember me checkbox', () => {
        render(<LoginPage />)
        expect(screen.getByText(/remember me/i)).toBeInTheDocument()
    })

    it('calls Google OAuth API when Google button clicked', async () => {
        const user = userEvent.setup()
        const mockApiGet = vi.mocked(api.get)
        mockApiGet.mockResolvedValueOnce({ data: { authorizationUrl: 'https://accounts.google.com/o/oauth2/auth' } })

        render(<LoginPage />)
        await user.click(screen.getByRole('button', { name: /continue with google/i }))

        await waitFor(() => {
            expect(mockApiGet).toHaveBeenCalledWith('/auth/oauth/google/authorize', expect.any(Object))
        })
    })

    it('shows validation error for empty email', async () => {
        const user = userEvent.setup()
        render(<LoginPage />)

        await user.click(screen.getByRole('button', { name: /sign in/i }))

        await waitFor(() => {
            expect(screen.getByText(/invalid email/i)).toBeInTheDocument()
        })
    })
})
