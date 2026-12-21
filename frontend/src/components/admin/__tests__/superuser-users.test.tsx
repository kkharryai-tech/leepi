import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'

const mockUseSuperuserUsersQuery = vi.fn()
const mockUseAdminUpdateUser = vi.fn()
const mockUseAdminDeleteUser = vi.fn()

vi.mock('@/hooks/queries/use-admin', () => ({
    useSuperuserUsersQuery: (...args: unknown[]) => mockUseSuperuserUsersQuery(...args),
}))

vi.mock('@/hooks/mutations/use-admin-mutations', () => ({
    useAdminUpdateUser: () => mockUseAdminUpdateUser(),
    useAdminDeleteUser: () => mockUseAdminDeleteUser(),
}))

import { SuperuserUsers } from '../superuser-users'

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
    })
    return ({ children }: { children: React.ReactNode }) =>
        createElement(QueryClientProvider, { client: queryClient }, children)
}

const mockUsers = {
    items: [
        {
            id: 'u1',
            email: 'alice@example.com',
            isActive: true,
            isSuperuser: false,
            isVerified: true,
            createdAt: '2026-01-15T00:00:00Z',
            fullName: 'Alice Smith',
        },
        {
            id: 'u2',
            email: 'bob@example.com',
            isActive: false,
            isSuperuser: true,
            isVerified: true,
            createdAt: '2026-02-01T00:00:00Z',
            fullName: 'Bob Jones',
        },
    ],
    total: 2,
    page: 1,
    perPage: 20,
    pages: 1,
}

describe('SuperuserUsers', () => {
    const mockMutate = vi.fn()
    const mockDeleteMutate = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
        mockUseAdminUpdateUser.mockReturnValue({ mutateAsync: mockMutate })
        mockUseAdminDeleteUser.mockReturnValue({ mutateAsync: mockDeleteMutate })
    })

    it('renders user table with correct data', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: mockUsers,
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('All Users')).toBeInTheDocument()
        expect(screen.getByText('2')).toBeInTheDocument() // total count badge
        expect(screen.getByText('alice@example.com')).toBeInTheDocument()
        expect(screen.getByText('bob@example.com')).toBeInTheDocument()
    })

    it('shows active/inactive badges', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: mockUsers,
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('Active')).toBeInTheDocument()
        expect(screen.getByText('Inactive')).toBeInTheDocument()
    })

    it('shows superuser badge for superusers', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: mockUsers,
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('Superuser')).toBeInTheDocument()
    })

    it('shows loading state', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: undefined,
            isLoading: true,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('Loading users...')).toBeInTheDocument()
    })

    it('shows empty state when no users', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: { items: [], total: 0, page: 1, perPage: 20, pages: 0 },
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('No users found.')).toBeInTheDocument()
    })

    it('renders search input', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: mockUsers,
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByPlaceholderText('Search by email...')).toBeInTheDocument()
    })

    it('shows pagination controls', () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: { ...mockUsers, total: 45, pages: 3 },
            isLoading: false,
        })

        render(<SuperuserUsers />, { wrapper: createWrapper() })

        expect(screen.getByText('Page 1 of 3')).toBeInTheDocument()
        expect(screen.getByText('Previous')).toBeInTheDocument()
        expect(screen.getByText('Next')).toBeInTheDocument()
    })

    it('debounces search input', async () => {
        mockUseSuperuserUsersQuery.mockReturnValue({
            data: mockUsers,
            isLoading: false,
        })

        const user = userEvent.setup()
        render(<SuperuserUsers />, { wrapper: createWrapper() })

        const input = screen.getByPlaceholderText('Search by email...')
        await user.type(input, 'alice')

        // Initially called with default params (no search)
        expect(mockUseSuperuserUsersQuery).toHaveBeenCalledWith(1, undefined, true)

        // After debounce, should be called with search term
        await waitFor(() => {
            const calls = mockUseSuperuserUsersQuery.mock.calls
            const lastCall = calls[calls.length - 1]
            expect(lastCall[1]).toBe('alice')
        }, { timeout: 1000 })
    })
})
