import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

const mockPush = vi.fn()
let mockPathname = '/chat'

vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
    usePathname: () => mockPathname,
}))

import { BottomTabBar } from '../BottomTabBar'

describe('BottomTabBar', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockPathname = '/chat'
    })

    it('renders 4 tabs: Sources, Chat, Studio, Settings', () => {
        render(<BottomTabBar />)

        expect(screen.getByText('Sources')).toBeInTheDocument()
        expect(screen.getByText('Chat')).toBeInTheDocument()
        expect(screen.getByText('Studio')).toBeInTheDocument()
        expect(screen.getByText('Settings')).toBeInTheDocument()
    })

    it('navigates to /documents when Sources tab is clicked', async () => {
        const user = userEvent.setup()
        render(<BottomTabBar />)

        await user.click(screen.getByText('Sources'))
        expect(mockPush).toHaveBeenCalledWith('/documents')
    })

    it('navigates to /chat when Chat tab is clicked', async () => {
        const user = userEvent.setup()
        render(<BottomTabBar />)

        await user.click(screen.getByText('Chat'))
        expect(mockPush).toHaveBeenCalledWith('/chat')
    })

    it('navigates to /studio when Studio tab is clicked', async () => {
        const user = userEvent.setup()
        render(<BottomTabBar />)

        await user.click(screen.getByText('Studio'))
        expect(mockPush).toHaveBeenCalledWith('/studio')
    })

    it('navigates to /settings when Settings tab is clicked', async () => {
        const user = userEvent.setup()
        render(<BottomTabBar />)

        await user.click(screen.getByText('Settings'))
        expect(mockPush).toHaveBeenCalledWith('/settings')
    })

    it('highlights the active tab based on current pathname', () => {
        mockPathname = '/documents'
        render(<BottomTabBar />)

        const sourcesTab = screen.getByText('Sources').closest('button')!
        const chatTab = screen.getByText('Chat').closest('button')!

        expect(sourcesTab.className).toContain('text-primary')
        expect(chatTab.className).not.toContain('text-primary')
    })

    it('highlights Chat tab for /chat sub-routes', () => {
        mockPathname = '/chat/sessions/abc-123'
        render(<BottomTabBar />)

        const chatTab = screen.getByText('Chat').closest('button')!
        expect(chatTab.className).toContain('text-primary')
    })

    it('highlights Studio tab for /studio sub-routes', () => {
        mockPathname = '/studio/builder'
        render(<BottomTabBar />)

        const studioTab = screen.getByText('Studio').closest('button')!
        expect(studioTab.className).toContain('text-primary')
    })

    it('highlights Settings tab when on /settings', () => {
        mockPathname = '/settings'
        render(<BottomTabBar />)

        const settingsTab = screen.getByText('Settings').closest('button')!
        expect(settingsTab.className).toContain('text-primary')
    })

    it('has md:hidden class for desktop hiding', () => {
        const { container } = render(<BottomTabBar />)
        const nav = container.firstElementChild!
        expect(nav.className).toContain('md:hidden')
    })
})
