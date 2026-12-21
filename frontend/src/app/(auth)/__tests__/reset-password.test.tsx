import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock next/navigation
const mockPush = vi.fn()
const mockGet = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
    useSearchParams: () => ({ get: mockGet }),
}))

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

import ResetPasswordPage from '../reset-password/page'
import api from '@/lib/api'
import { toast } from 'sonner'

describe('ResetPasswordPage', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('shows invalid link message when no token', () => {
        mockGet.mockReturnValue(null)
        render(<ResetPasswordPage />)
        expect(screen.getByText('Invalid reset link')).toBeInTheDocument()
    })

    it('shows request new link button when no token', () => {
        mockGet.mockReturnValue(null)
        render(<ResetPasswordPage />)
        expect(screen.getByRole('button', { name: /request a new link/i })).toBeInTheDocument()
    })

    it('renders password form when token is present', () => {
        mockGet.mockImplementation((key: string) => key === 'token' ? 'valid-token' : null)
        render(<ResetPasswordPage />)
        expect(screen.getByText('Set new password')).toBeInTheDocument()
        expect(screen.getByLabelText('New Password')).toBeInTheDocument()
        expect(screen.getByLabelText('Confirm Password')).toBeInTheDocument()
    })

    it('shows password strength meter when typing', async () => {
        const user = userEvent.setup()
        mockGet.mockImplementation((key: string) => key === 'token' ? 'valid-token' : null)
        render(<ResetPasswordPage />)

        await user.type(screen.getByLabelText('New Password'), 'test')

        await waitFor(() => {
            expect(screen.getByText('Weak')).toBeInTheDocument()
        })
    })

    it('validates passwords match', async () => {
        const user = userEvent.setup()
        mockGet.mockImplementation((key: string) => key === 'token' ? 'valid-token' : null)
        render(<ResetPasswordPage />)

        await user.type(screen.getByLabelText('New Password'), 'TestPass1!')
        await user.type(screen.getByLabelText('Confirm Password'), 'Different1!')
        await user.click(screen.getByRole('button', { name: /reset password/i }))

        await waitFor(() => {
            expect(screen.getByText(/passwords don't match/i)).toBeInTheDocument()
        })
    })

    it('calls API with token and password on valid submission', async () => {
        const user = userEvent.setup()
        mockGet.mockImplementation((key: string) => key === 'token' ? 'valid-token' : null)
        const mockPost = vi.mocked(api.post)
        mockPost.mockResolvedValueOnce({ data: {} })

        render(<ResetPasswordPage />)

        await user.type(screen.getByLabelText('New Password'), 'TestPass1!')
        await user.type(screen.getByLabelText('Confirm Password'), 'TestPass1!')
        await user.click(screen.getByRole('button', { name: /reset password/i }))

        await waitFor(() => {
            expect(mockPost).toHaveBeenCalledWith('/auth/password/reset/verify', {
                token: 'valid-token',
                new_password: 'TestPass1!',
            })
        })
    })

    it('redirects to login on success', async () => {
        const user = userEvent.setup()
        mockGet.mockImplementation((key: string) => key === 'token' ? 'valid-token' : null)
        vi.mocked(api.post).mockResolvedValueOnce({ data: {} })

        render(<ResetPasswordPage />)

        await user.type(screen.getByLabelText('New Password'), 'TestPass1!')
        await user.type(screen.getByLabelText('Confirm Password'), 'TestPass1!')
        await user.click(screen.getByRole('button', { name: /reset password/i }))

        await waitFor(() => {
            expect(mockPush).toHaveBeenCalledWith('/login')
        })
    })
})
