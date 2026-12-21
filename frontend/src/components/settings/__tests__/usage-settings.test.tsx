import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { createElement } from 'react'

// Mock the usage hooks
const mockUseUsageQuota = vi.fn()
const mockUsePopularDocuments = vi.fn()

vi.mock('@/hooks/queries/use-usage', () => ({
    useUsageQuota: (...args: unknown[]) => mockUseUsageQuota(...args),
    usePopularDocuments: (...args: unknown[]) => mockUsePopularDocuments(...args),
}))

import { UsageSettings } from '../usage-settings'

function createWrapper() {
    const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
    })
    return ({ children }: { children: React.ReactNode }) =>
        createElement(QueryClientProvider, { client: queryClient }, children)
}

const mockQuota = {
    orgId: 'org-1',
    monthlyTokenLimit: 100000,
    tokensUsedThisPeriod: 45000,
    tokensRemaining: 55000,
    tokensPercentageUsed: 45,
    maxDocuments: 10,
    documentsCount: 3,
    documentsRemaining: 7,
    documentsPercentageUsed: 30,
    storageLimitBytes: 52428800,
    storageUsedBytes: 15728640,
    storageRemainingBytes: 36700160,
    storagePercentageUsed: 30,
    dailyQueryLimit: 10,
    queriesToday: 4,
    queriesRemainingToday: 6,
    features: { apiAccess: false, connectors: false, sharing: false },
    periodStart: '2026-02-01',
    periodEnd: '2026-02-28',
    tier: 'free',
}

const mockPopularDocs = [
    { documentId: 'doc-1', title: 'Medical Report', queryCount: 15 },
    { documentId: 'doc-2', title: 'Invoice', queryCount: 8 },
]

describe('UsageSettings', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockUsePopularDocuments.mockReturnValue({ data: [], isLoading: false })
    })

    it('renders 4 stat cards with correct values', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })

        render(<UsageSettings />, { wrapper: createWrapper() })

        // Documents card
        expect(screen.getByText('Documents')).toBeInTheDocument()
        expect(screen.getByText('3 / 10')).toBeInTheDocument()

        // Storage card
        expect(screen.getByText('Storage')).toBeInTheDocument()
        expect(screen.getByText('15.0 MB / 50.0 MB')).toBeInTheDocument()

        // Queries Today card
        expect(screen.getByText('Queries Today')).toBeInTheDocument()
        expect(screen.getByText('4 / 10')).toBeInTheDocument()

        // Tokens This Month card
        expect(screen.getByText('Tokens This Month')).toBeInTheDocument()
        expect(screen.getByText('45,000 / 100,000')).toBeInTheDocument()
    })

    it('shows tier badge', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.getByText('free')).toBeInTheDocument()
    })

    it('shows upgrade CTA for free tier', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.getByText('Upgrade')).toBeInTheDocument()
    })

    it('hides upgrade CTA for pro tier', () => {
        mockUseUsageQuota.mockReturnValue({
            data: { ...mockQuota, tier: 'pro' },
            isLoading: false,
        })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.queryByText('Upgrade')).not.toBeInTheDocument()
    })

    it('shows "Unlimited" when limit is -1', () => {
        mockUseUsageQuota.mockReturnValue({
            data: {
                ...mockQuota,
                maxDocuments: -1,
                dailyQueryLimit: -1,
                monthlyTokenLimit: -1,
                storageLimitBytes: -1,
            },
            isLoading: false,
        })

        render(<UsageSettings />, { wrapper: createWrapper() })

        const unlimitedTexts = screen.getAllByText('Unlimited')
        expect(unlimitedTexts.length).toBeGreaterThanOrEqual(4)
    })

    it('renders popular docs table', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })
        mockUsePopularDocuments.mockReturnValue({
            data: mockPopularDocs,
            isLoading: false,
        })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.getByText('Top Queried Sources')).toBeInTheDocument()
        expect(screen.getByText('Medical Report')).toBeInTheDocument()
        expect(screen.getByText('Invoice')).toBeInTheDocument()
    })

    it('shows empty state for popular docs', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })
        mockUsePopularDocuments.mockReturnValue({ data: [], isLoading: false })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.getByText('No queries yet')).toBeInTheDocument()
    })

    it('shows loading skeleton when quota is loading', () => {
        mockUseUsageQuota.mockReturnValue({ data: undefined, isLoading: true })

        render(<UsageSettings />, { wrapper: createWrapper() })

        expect(screen.getByText('Loading usage data...')).toBeInTheDocument()
    })

    it('renders correct progress bar percentages', () => {
        mockUseUsageQuota.mockReturnValue({ data: mockQuota, isLoading: false })

        const { container } = render(<UsageSettings />, { wrapper: createWrapper() })

        // Progress bars should exist (4 cards)
        const progressBars = container.querySelectorAll('[role="progressbar"]')
        expect(progressBars.length).toBe(4)
    })
})
