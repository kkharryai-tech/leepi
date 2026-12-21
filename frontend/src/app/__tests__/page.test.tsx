import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'

const mockReplace = vi.fn()
const mockPush = vi.fn()
let mockSearchParams = new URLSearchParams()

vi.mock('next/navigation', () => ({
    useRouter: () => ({ replace: mockReplace, push: mockPush }),
    useSearchParams: () => mockSearchParams,
}))

let mockIsAuthenticated = false
vi.mock('@/stores/auth-store', () => {
    const useAuth: any = () => ({ isAuthenticated: mockIsAuthenticated })
    useAuth.persist = {
        hasHydrated: () => true,
        onFinishHydration: () => () => {},
    }
    return { useAuth }
})

vi.mock('@/components/theme-provider', () => ({
    useTheme: () => ({ theme: 'dark', setTheme: vi.fn() }),
}))

// Mock CommandPalette since it's used in LandingHero
vi.mock('@/components/ui/command-palette', () => ({
    CommandPalette: () => null,
}))

vi.mock('@/components/ui/leepi-logo', () => ({
    LeepiLogo: ({ size, variant }: any) => (
        <span data-testid="leepi-logo" data-size={size} data-variant={variant}>
            Leepi
        </span>
    ),
}))

import HomePage from '../page'

describe('HomePage', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockSearchParams = new URLSearchParams()
        mockIsAuthenticated = false
    })

    describe('Unauthenticated users', () => {
        it('renders LandingHero for unauthenticated users', async () => {
            mockIsAuthenticated = false
            render(<HomePage />)

            await waitFor(() => {
                expect(screen.getByPlaceholderText(/search, analyze/i)).toBeInTheDocument()
            })
        })

        it('does not redirect unauthenticated users', async () => {
            mockIsAuthenticated = false
            render(<HomePage />)

            await waitFor(() => {
                expect(screen.getByPlaceholderText(/search, analyze/i)).toBeInTheDocument()
            })
            expect(mockReplace).not.toHaveBeenCalled()
        })

        it('does not render the Learn more link, copyright, or About/Pricing/Privacy/Terms links', async () => {
            mockIsAuthenticated = false
            render(<HomePage />)

            await waitFor(() => {
                expect(screen.getByRole('textbox')).toBeInTheDocument()
            })
            expect(screen.queryByText(/learn more about leepi/i)).not.toBeInTheDocument()
            expect(screen.queryByText(/© 2026 Leepi\.ai/)).not.toBeInTheDocument()
            expect(screen.queryByRole('link', { name: 'About' })).not.toBeInTheDocument()
            expect(screen.queryByRole('link', { name: 'Pricing' })).not.toBeInTheDocument()
            expect(screen.queryByRole('link', { name: 'Privacy' })).not.toBeInTheDocument()
            expect(screen.queryByRole('link', { name: 'Terms' })).not.toBeInTheDocument()
        })
    })

    describe('Authenticated users — redirect to /chat', () => {
        it('redirects auth users to /chat', async () => {
            mockIsAuthenticated = true
            render(<HomePage />)

            await waitFor(() => {
                expect(mockReplace).toHaveBeenCalledWith('/chat')
            })
        })

        it('redirects with ?q= preserved', async () => {
            mockIsAuthenticated = true
            mockSearchParams = new URLSearchParams('q=hello+world')
            render(<HomePage />)

            await waitFor(() => {
                expect(mockReplace).toHaveBeenCalledWith('/chat?q=hello world')
            })
        })

        it('redirects ?session=X to /chat/sessions/X', async () => {
            mockIsAuthenticated = true
            mockSearchParams = new URLSearchParams('session=abc-123')
            render(<HomePage />)

            await waitFor(() => {
                expect(mockReplace).toHaveBeenCalledWith('/chat/sessions/abc-123')
            })
        })
    })
})
