import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { AppearanceSettings } from '../appearance-settings'

const mockSetTheme = vi.fn()
vi.mock('@/components/theme-provider', () => ({
    useTheme: () => ({ theme: 'dark', setTheme: mockSetTheme }),
}))

describe('AppearanceSettings', () => {
    it('renders three theme options', () => {
        render(<AppearanceSettings />)
        expect(screen.getByText('Dark')).toBeInTheDocument()
        expect(screen.getByText('Light')).toBeInTheDocument()
        expect(screen.getByText('System')).toBeInTheDocument()
    })

    it('highlights the active theme', () => {
        render(<AppearanceSettings />)
        const darkButton = screen.getByText('Dark').closest('button')!
        expect(darkButton.className).toContain('border-primary')
    })

    it('calls setTheme on click', async () => {
        const user = userEvent.setup()
        render(<AppearanceSettings />)

        await user.click(screen.getByText('Light'))
        expect(mockSetTheme).toHaveBeenCalledWith('light')
    })
})
