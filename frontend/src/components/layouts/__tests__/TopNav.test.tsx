import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// cmdk (used by CommandPaletteTrigger) requires these in jsdom
class MockResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
}
global.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver
Element.prototype.scrollIntoView = vi.fn()

import { TopNav } from '../TopNav'

const mockPush = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
    usePathname: () => '/documents',
}))

vi.mock('@/stores/auth-store', () => ({
    useAuth: () => ({
        user: { name: 'Test User', email: 'test@example.com' },
        logout: vi.fn(),
    }),
}))

vi.mock('@/components/theme-provider', () => ({
    useTheme: () => ({ theme: 'dark', setTheme: vi.fn() }),
}))

describe('TopNav', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders the command palette trigger button with search text', () => {
        render(<TopNav />)
        expect(screen.getByText('Search...')).toBeInTheDocument()
    })

    it('renders the ⌘K keyboard hint', () => {
        render(<TopNav />)
        expect(screen.getByText('K')).toBeInTheDocument()
    })

    it('opens command palette when trigger button is clicked', async () => {
        const user = userEvent.setup()
        render(<TopNav />)

        const trigger = screen.getByText('Search...').closest('button')!
        await user.click(trigger)

        expect(screen.getByPlaceholderText('Search or type a command...')).toBeInTheDocument()
    })
})
