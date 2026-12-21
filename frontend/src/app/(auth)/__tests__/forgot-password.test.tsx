import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock API
vi.mock('@/lib/api', () => ({
    default: {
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

import ForgotPasswordPage from '../forgot-password/page'
import api from '@/lib/api'

describe('ForgotPasswordPage', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders email form', () => {
        render(<ForgotPasswordPage />)
        expect(screen.getByText('Reset your password')).toBeInTheDocument()
        expect(screen.getByLabelText(/email/i)).toBeInTheDocument()
    })

    it('renders send reset link button', () => {
        render(<ForgotPasswordPage />)
        expect(screen.getByRole('button', { name: /send reset link/i })).toBeInTheDocument()
    })

    it('renders back to sign in link', () => {
        render(<ForgotPasswordPage />)
        expect(screen.getByText(/back to sign in/i)).toBeInTheDocument()
    })

    it('calls API on submit', async () => {
        const user = userEvent.setup()
        const mockPost = vi.mocked(api.post)
        mockPost.mockResolvedValueOnce({ data: {} })

        render(<ForgotPasswordPage />)

        await user.type(screen.getByLabelText(/email/i), 'test@example.com')
        await user.click(screen.getByRole('button', { name: /send reset link/i }))

        await waitFor(() => {
            expect(mockPost).toHaveBeenCalledWith('/auth/password/reset/request', { email: 'test@example.com' })
        })
    })

    it('shows success state after submission', async () => {
        const user = userEvent.setup()
        const mockPost = vi.mocked(api.post)
        mockPost.mockResolvedValueOnce({ data: {} })

        render(<ForgotPasswordPage />)

        await user.type(screen.getByLabelText(/email/i), 'test@example.com')
        await user.click(screen.getByRole('button', { name: /send reset link/i }))

        await waitFor(() => {
            expect(screen.getByText('Check your email')).toBeInTheDocument()
        })
    })

    it('does not call API when email is empty', async () => {
        const user = userEvent.setup()
        const mockPost = vi.mocked(api.post)

        render(<ForgotPasswordPage />)
        await user.click(screen.getByRole('button', { name: /send reset link/i }))

        await waitFor(() => {
            expect(mockPost).not.toHaveBeenCalled()
        })
    })
})
