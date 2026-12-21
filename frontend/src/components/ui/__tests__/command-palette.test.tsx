import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// cmdk requires ResizeObserver and scrollIntoView in jsdom
class MockResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
}
global.ResizeObserver = MockResizeObserver as unknown as typeof ResizeObserver
Element.prototype.scrollIntoView = vi.fn()

import { CommandPalette, CommandPaletteTrigger } from '../command-palette'

const mockPush = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
}))

vi.mock('@/components/theme-provider', () => ({
    useTheme: () => ({ theme: 'dark', setTheme: vi.fn() }),
}))

describe('CommandPalette', () => {
    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('opens on Cmd+K in uncontrolled mode', () => {
        render(<CommandPalette />)

        expect(screen.queryByPlaceholderText('Search or type a command...')).not.toBeInTheDocument()

        fireEvent.keyDown(document, { key: 'k', metaKey: true })

        expect(screen.getByPlaceholderText('Search or type a command...')).toBeInTheDocument()
    })

    it('closes on Escape', async () => {
        render(<CommandPalette />)

        fireEvent.keyDown(document, { key: 'k', metaKey: true })
        expect(screen.getByPlaceholderText('Search or type a command...')).toBeInTheDocument()

        fireEvent.keyDown(document, { key: 'Escape' })
        await waitFor(() => {
            expect(screen.queryByPlaceholderText('Search or type a command...')).not.toBeInTheDocument()
        })
    })

    it('renders in controlled mode when open prop is true', () => {
        render(<CommandPalette open={true} onOpenChange={vi.fn()} />)
        expect(screen.getByPlaceholderText('Search or type a command...')).toBeInTheDocument()
    })

    it('renders all navigation actions', () => {
        render(<CommandPalette open={true} onOpenChange={vi.fn()} />)

        expect(screen.getByText('Go Home')).toBeInTheDocument()
        expect(screen.getByText('New Chat')).toBeInTheDocument()
        expect(screen.getByText('Documents')).toBeInTheDocument()
        expect(screen.getByText('Chat Sessions')).toBeInTheDocument()
        expect(screen.getByText('Usage')).toBeInTheDocument()
        expect(screen.getByText('Settings')).toBeInTheDocument()
    })
})

describe('CommandPaletteTrigger', () => {
    it('renders the search button with ⌘K hint', () => {
        render(<CommandPaletteTrigger />)

        expect(screen.getByText('Search...')).toBeInTheDocument()
        expect(screen.getByText('K')).toBeInTheDocument()
    })

    it('opens the command palette on click', async () => {
        const user = userEvent.setup()
        render(<CommandPaletteTrigger />)

        const trigger = screen.getByText('Search...').closest('button')!
        await user.click(trigger)

        expect(screen.getByPlaceholderText('Search or type a command...')).toBeInTheDocument()
    })
})
