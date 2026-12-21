import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock next/navigation
const mockPush = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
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

import RegisterPage from '../register/page'
import api from '@/lib/api'

describe('RegisterPage', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders full name, email, and password fields', () => {
        render(<RegisterPage />)
        expect(screen.getByLabelText(/full name/i)).toBeInTheDocument()
        expect(screen.getByLabelText(/email/i)).toBeInTheDocument()
        expect(screen.getByLabelText('Password')).toBeInTheDocument()
    })

    it('renders Google OAuth button', () => {
        render(<RegisterPage />)
        expect(screen.getByRole('button', { name: /sign up with google/i })).toBeInTheDocument()
    })

    it('renders "Or continue with email" divider', () => {
        render(<RegisterPage />)
        expect(screen.getByText(/or continue with email/i)).toBeInTheDocument()
    })

    it('renders sign in link', () => {
        render(<RegisterPage />)
        expect(screen.getByText(/sign in/i)).toBeInTheDocument()
    })

    it('has password visibility toggle', () => {
        render(<RegisterPage />)
        expect(screen.getByRole('button', { name: /show password/i })).toBeInTheDocument()
    })

    it('shows password strength meter when typing', async () => {
        const user = userEvent.setup()
        render(<RegisterPage />)

        const passwordInput = screen.getByLabelText('Password')
        await user.type(passwordInput, 'test')

        await waitFor(() => {
            expect(screen.getByText('Weak')).toBeInTheDocument()
        })
    })

    it('shows requirement checklist', async () => {
        const user = userEvent.setup()
        render(<RegisterPage />)

        await user.type(screen.getByLabelText('Password'), 'a')

        await waitFor(() => {
            expect(screen.getByText('At least 8 characters')).toBeInTheDocument()
            expect(screen.getByText('One uppercase letter')).toBeInTheDocument()
        })
    })

    it('calls API on valid form submission', async () => {
        const user = userEvent.setup()
        const mockPost = vi.mocked(api.post)
        mockPost.mockResolvedValueOnce({ data: {} })

        render(<RegisterPage />)

        await user.type(screen.getByLabelText(/full name/i), 'Test User')
        await user.type(screen.getByLabelText(/email/i), 'test@example.com')
        await user.type(screen.getByLabelText('Password'), 'TestPass1!')

        await user.click(screen.getByRole('button', { name: /create account/i }))

        await waitFor(() => {
            expect(mockPost).toHaveBeenCalledWith('/auth/register', {
                full_name: 'Test User',
                email: 'test@example.com',
                password: 'TestPass1!',
            })
        })
    })

    it('shows validation error for weak password', async () => {
        const user = userEvent.setup()
        render(<RegisterPage />)

        await user.type(screen.getByLabelText(/full name/i), 'Test')
        await user.type(screen.getByLabelText(/email/i), 'test@example.com')
        await user.type(screen.getByLabelText('Password'), 'weak')
        await user.click(screen.getByRole('button', { name: /create account/i }))

        await waitFor(() => {
            // Zod error rendered in destructive text
            const errors = screen.getAllByText(/at least 8 characters/i)
            const zodError = errors.find(el => el.classList.contains('text-destructive'))
            expect(zodError).toBeTruthy()
        })
    })

    it('calls Google OAuth API when Google button clicked', async () => {
        const user = userEvent.setup()
        const mockApiGet = vi.mocked(api.get)
        mockApiGet.mockResolvedValueOnce({ data: { authorizationUrl: 'https://accounts.google.com' } })

        render(<RegisterPage />)
        await user.click(screen.getByRole('button', { name: /sign up with google/i }))

        await waitFor(() => {
            expect(mockApiGet).toHaveBeenCalledWith('/auth/oauth/google/authorize', expect.any(Object))
        })
    })
})
