import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        patch: vi.fn(),
    },
}))

vi.mock('sonner', () => ({
    toast: { success: vi.fn(), error: vi.fn() },
}))

import api from '@/lib/api'
import { toast } from 'sonner'
import { ProfileSettings } from '../profile-settings'

const mockUser = {
    id: 'u1',
    email: 'test@example.com',
    is_active: true,
    is_verified: true,
    is_superuser: false,
    profile: {
        display_name: 'Test User',
        avatar_url: null,
        bio: 'A test bio',
        timezone: 'UTC',
        language: 'en',
    },
    preferences: null,
}

describe('ProfileSettings', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        ;(api.get as ReturnType<typeof vi.fn>).mockResolvedValue({ data: mockUser })
        ;(api.patch as ReturnType<typeof vi.fn>).mockResolvedValue({ data: mockUser.profile })
    })

    it('renders loading skeleton while fetching', () => {
        ;(api.get as ReturnType<typeof vi.fn>).mockReturnValue(new Promise(() => {}))
        render(<ProfileSettings />)
        expect(screen.getByText('Profile')).toBeInTheDocument()
        expect(screen.queryByDisplayValue('Test User')).not.toBeInTheDocument()
    })

    it('displays name and email after fetch', async () => {
        render(<ProfileSettings />)
        await waitFor(() => {
            expect(screen.getByDisplayValue('Test User')).toBeInTheDocument()
        })
        expect(screen.getByDisplayValue('test@example.com')).toBeInTheDocument()
    })

    it('calls PATCH /users/me/profile on save', async () => {
        const user = userEvent.setup()
        render(<ProfileSettings />)

        await waitFor(() => {
            expect(screen.getByDisplayValue('Test User')).toBeInTheDocument()
        })

        const nameInput = screen.getByDisplayValue('Test User')
        await user.clear(nameInput)
        await user.type(nameInput, 'New Name')

        const saveButton = screen.getByRole('button', { name: /save/i })
        await user.click(saveButton)

        expect(api.patch).toHaveBeenCalledWith('/users/me/profile', {
            display_name: 'New Name',
        })
    })

    it('shows success toast on save', async () => {
        const user = userEvent.setup()
        render(<ProfileSettings />)

        await waitFor(() => {
            expect(screen.getByDisplayValue('Test User')).toBeInTheDocument()
        })

        const nameInput = screen.getByDisplayValue('Test User')
        await user.clear(nameInput)
        await user.type(nameInput, 'Updated')

        await user.click(screen.getByRole('button', { name: /save/i }))

        await waitFor(() => {
            expect(toast.success).toHaveBeenCalledWith('Profile updated')
        })
    })

    it('disables save button when no changes', async () => {
        render(<ProfileSettings />)

        await waitFor(() => {
            expect(screen.getByDisplayValue('Test User')).toBeInTheDocument()
        })

        const saveButton = screen.getByRole('button', { name: /save/i })
        expect(saveButton).toBeDisabled()
    })
})
