import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'

const mockUseSuperuserOrgsQuery = vi.fn()
const mockUseOrgLimitsQuery = vi.fn()
const mockUseChangeTierMutation = vi.fn()

vi.mock('@/hooks/queries/use-admin', () => ({
    useSuperuserOrgsQuery: (...args: unknown[]) => mockUseSuperuserOrgsQuery(...args),
    useOrgLimitsQuery: (...args: unknown[]) => mockUseOrgLimitsQuery(...args),
}))

vi.mock('@/hooks/mutations/use-admin-mutations', () => ({
    useChangeTierMutation: () => mockUseChangeTierMutation(),
}))

import { SuperuserOrganizations } from '../superuser-organizations'

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
    })
    return ({ children }: { children: React.ReactNode }) =>
        createElement(QueryClientProvider, { client: queryClient }, children)
}

const mockOrgs = {
    items: [
        {
            id: 'org-1',
            name: 'Acme Corp',
            slug: 'acme-corp',
            subscriptionTier: 'pro',
            memberCount: 5,
            documentCount: 42,
            storageUsedBytes: 10485760,
            createdAt: '2026-01-10T00:00:00Z',
        },
        {
            id: 'org-2',
            name: 'Beta LLC',
            slug: 'beta-llc',
            subscriptionTier: 'free',
            memberCount: 1,
            documentCount: 3,
            storageUsedBytes: 524288,
            createdAt: '2026-02-20T00:00:00Z',
        },
    ],
    total: 2,
    page: 1,
    perPage: 20,
    pages: 1,
}

describe('SuperuserOrganizations', () => {
    const mockMutate = vi.fn()

    beforeEach(() => {
        vi.clearAllMocks()
        mockUseOrgLimitsQuery.mockReturnValue({ data: undefined, isLoading: false })
        mockUseChangeTierMutation.mockReturnValue({ mutateAsync: mockMutate })
    })

    it('renders organization table with correct data', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: mockOrgs,
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('Organizations')).toBeInTheDocument()
        expect(screen.getByText('2')).toBeInTheDocument() // total count badge
        expect(screen.getByText('Acme Corp')).toBeInTheDocument()
        expect(screen.getByText('Beta LLC')).toBeInTheDocument()
    })

    it('shows tier badges', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: mockOrgs,
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('pro')).toBeInTheDocument()
        expect(screen.getByText('free')).toBeInTheDocument()
    })

    it('shows member and document counts', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: mockOrgs,
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('5')).toBeInTheDocument() // member count
        expect(screen.getByText('42')).toBeInTheDocument() // doc count
    })

    it('shows loading state', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: undefined,
            isLoading: true,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('Loading organizations...')).toBeInTheDocument()
    })

    it('shows empty state', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: { items: [], total: 0, page: 1, perPage: 20, pages: 0 },
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('No organizations found.')).toBeInTheDocument()
    })

    it('renders search input', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: mockOrgs,
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByPlaceholderText('Search by name...')).toBeInTheDocument()
    })

    it('shows pagination controls when multiple pages', () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: { ...mockOrgs, total: 45, pages: 3 },
            isLoading: false,
        })

        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        expect(screen.getByText('Page 1 of 3')).toBeInTheDocument()
    })

    it('debounces search input', async () => {
        mockUseSuperuserOrgsQuery.mockReturnValue({
            data: mockOrgs,
            isLoading: false,
        })

        const user = userEvent.setup()
        render(<SuperuserOrganizations />, { wrapper: createWrapper() })

        const input = screen.getByPlaceholderText('Search by name...')
        await user.type(input, 'acme')

        await waitFor(() => {
            const calls = mockUseSuperuserOrgsQuery.mock.calls
            const lastCall = calls[calls.length - 1]
            expect(lastCall[1]).toBe('acme')
        }, { timeout: 1000 })
    })
})
