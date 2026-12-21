import { render, screen, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'

// Mock localStorage
const mockLocalStorage: Record<string, string> = {}
const localStorageMock = {
    getItem: vi.fn((key: string) => mockLocalStorage[key] ?? null),
    setItem: vi.fn((key: string, value: string) => { mockLocalStorage[key] = value }),
    removeItem: vi.fn((key: string) => { delete mockLocalStorage[key] }),
    clear: vi.fn(() => { Object.keys(mockLocalStorage).forEach((k) => delete mockLocalStorage[k]) }),
}
Object.defineProperty(window, 'localStorage', { value: localStorageMock })

import { StudioRenameBanner } from '../studio-rename-banner'

describe('StudioRenameBanner', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        localStorageMock.clear()
    })

    it('shows banner when not previously dismissed', () => {
        render(<StudioRenameBanner />)
        expect(screen.getByText(/Workflows is now/)).toBeInTheDocument()
        expect(screen.getByText('Studio')).toBeInTheDocument()
    })

    it('hides banner when previously dismissed', () => {
        mockLocalStorage['leepi:studio-banner-dismissed'] = '1'
        render(<StudioRenameBanner />)
        expect(screen.queryByText(/Workflows is now/)).not.toBeInTheDocument()
    })

    it('dismiss button hides the banner', () => {
        render(<StudioRenameBanner />)
        expect(screen.getByText(/Workflows is now/)).toBeInTheDocument()

        fireEvent.click(screen.getByLabelText('Dismiss banner'))
        expect(screen.queryByText(/Workflows is now/)).not.toBeInTheDocument()
    })

    it('dismiss persists to localStorage', () => {
        render(<StudioRenameBanner />)
        fireEvent.click(screen.getByLabelText('Dismiss banner'))
        expect(localStorageMock.setItem).toHaveBeenCalledWith('leepi:studio-banner-dismissed', '1')
    })

    it('checks localStorage on mount', () => {
        render(<StudioRenameBanner />)
        expect(localStorageMock.getItem).toHaveBeenCalledWith('leepi:studio-banner-dismissed')
    })
})
