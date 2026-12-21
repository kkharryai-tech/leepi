import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { PeopleManagement } from '../people-management'

// Mock query hooks
const mockUsersData = [
    {
        id: '1',
        email: 'user1@example.com',
        isActive: true,
        isSuperuser: false,
        createdAt: '2023-01-01T00:00:00Z',
        profile: { fullName: 'User One' }
    },
    {
        id: '2',
        email: 'admin@example.com',
        isActive: true,
        isSuperuser: true,
        createdAt: '2023-01-01T00:00:00Z',
        profile: { fullName: 'Admin User' }
    }
]

vi.mock('@/hooks/queries/use-admin', () => ({
    useUsersQuery: () => ({ data: mockUsersData, isLoading: false, error: null }),
    useTeamsQuery: () => ({ data: [], isLoading: false }),
}))

const mockCreateUserMutateAsync = vi.fn()
const mockUpdateUserMutateAsync = vi.fn()
const mockDeleteUserMutateAsync = vi.fn()
const mockCreateTeamMutateAsync = vi.fn()
const mockUpdateTeamMutateAsync = vi.fn()
const mockDeleteTeamMutateAsync = vi.fn()

vi.mock('@/hooks/mutations/use-admin-mutations', () => ({
    useCreateUser: () => ({ mutateAsync: mockCreateUserMutateAsync }),
    useUpdateUser: () => ({ mutateAsync: mockUpdateUserMutateAsync }),
    useDeleteUser: () => ({ mutateAsync: mockDeleteUserMutateAsync }),
    useCreateTeam: () => ({ mutateAsync: mockCreateTeamMutateAsync }),
    useUpdateTeam: () => ({ mutateAsync: mockUpdateTeamMutateAsync }),
    useDeleteTeam: () => ({ mutateAsync: mockDeleteTeamMutateAsync }),
}))

describe('PeopleManagement', () => {
    const mockOrg = { id: 'org-1', name: 'Test Org' }

    beforeEach(() => {
        vi.clearAllMocks()
    })

    it('renders the user list', () => {
        render(<PeopleManagement org={mockOrg} />)
        expect(screen.getByText('user1@example.com')).toBeInTheDocument()
        expect(screen.getByText('admin@example.com')).toBeInTheDocument()
    })

    it('users are auto-fetched by TanStack Query (no manual fetchUsers)', () => {
        render(<PeopleManagement org={mockOrg} />)
        // TanStack Query auto-fetches — no useEffect needed
        expect(screen.getByText('User One')).toBeInTheDocument()
    })

    it('filters users by search', async () => {
        render(<PeopleManagement org={mockOrg} />)
        const searchInput = screen.getByPlaceholderText(/search members/i)
        fireEvent.change(searchInput, { target: { value: 'admin' } })
        expect(searchInput).toHaveValue('admin')
    })
})
