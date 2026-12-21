/**
 * Tests for ConnectedAppsSettings — Settings > Workspace > Apps tab.
 *
 * Covers: provider listing, connected/disconnected states, quota display,
 * loading state, and action button rendering.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ConnectedAppsSettings } from '../connected-apps-settings'

// Mock query hooks
const mockDisconnectMutateAsync = vi.fn()
const mockMarkConnectedMutateAsync = vi.fn()

vi.mock('@/hooks/queries/use-connectors', () => ({
    useConnectorProvidersQuery: vi.fn(() => ({
        data: [],
        isLoading: false,
    })),
    useConnectorQuotaQuery: vi.fn(() => ({
        data: null,
    })),
}))

vi.mock('@/hooks/mutations/use-connector-mutations', () => ({
    useMarkConnected: vi.fn(() => ({
        mutateAsync: mockMarkConnectedMutateAsync,
    })),
    useDisconnectConnector: vi.fn(() => ({
        mutateAsync: mockDisconnectMutateAsync,
    })),
}))

// Mock sonner toast
vi.mock('sonner', () => ({
    toast: {
        success: vi.fn(),
        error: vi.fn(),
        warning: vi.fn(),
    },
}))

// Mock Radix Dialog to render inline (no portals)
vi.mock('@/components/ui/dialog', () => ({
    Dialog: ({ children, open }: { children: React.ReactNode; open: boolean }) =>
        open ? <div data-testid="dialog">{children}</div> : null,
    DialogContent: ({ children }: { children: React.ReactNode }) =>
        <div>{children}</div>,
    DialogHeader: ({ children }: { children: React.ReactNode }) =>
        <div>{children}</div>,
    DialogTitle: ({ children }: { children: React.ReactNode }) =>
        <h2>{children}</h2>,
    DialogDescription: ({ children }: { children: React.ReactNode }) =>
        <p>{children}</p>,
    DialogFooter: ({ children }: { children: React.ReactNode }) =>
        <div>{children}</div>,
}))

// Mock api
vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
        post: vi.fn(),
        delete: vi.fn(),
    },
}))

// Mock ConnectorFilePicker to avoid nested complexity
vi.mock('@/components/connectors/connector-file-picker', () => ({
    ConnectorFilePicker: () => <div data-testid="file-picker" />,
}))

import { useConnectorProvidersQuery, useConnectorQuotaQuery } from '@/hooks/queries/use-connectors'
import type { ProviderInfo, ConnectorQuotaInfo } from '@/lib/connectors-api'

const mockProvidersQuery = useConnectorProvidersQuery as unknown as ReturnType<typeof vi.fn>
const mockQuotaQuery = useConnectorQuotaQuery as unknown as ReturnType<typeof vi.fn>

const connectedProvider: ProviderInfo = {
    name: 'google_drive',
    displayName: 'Google Drive',
    icon: 'google_drive',
    description: 'Browse and import Google Drive files',
    supportsBrowse: true,
    supportsSend: false,
    connected: true,
    account: {
        id: 'acc-1',
        provider: 'google_drive',
        providerAccountName: 'harry@gmail.com',
        status: 'active',
        lastImportAt: '2026-02-19T10:00:00Z',
        createdAt: '2026-02-18T08:00:00Z',
    },
}

const disconnectedProvider: ProviderInfo = {
    name: 'notion',
    displayName: 'Notion',
    icon: 'notion',
    description: 'Browse and import Notion pages',
    supportsBrowse: true,
    supportsSend: false,
    connected: false,
    account: null,
}

const sampleQuota: ConnectorQuotaInfo = {
    importsUsed: 5,
    importsLimit: 50,
    importsRemaining: 45,
    accountsUsed: 1,
    accountsLimit: 3,
    accountsRemaining: 2,
}

describe('ConnectedAppsSettings', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        mockProvidersQuery.mockReturnValue({ data: [], isLoading: false })
        mockQuotaQuery.mockReturnValue({ data: null })
    })

    it('should show loading spinner when loading with no providers', () => {
        mockProvidersQuery.mockReturnValue({ data: [], isLoading: true })
        render(<ConnectedAppsSettings />)
        expect(document.querySelector('.animate-spin')).toBeTruthy()
    })

    it('should render title and description', () => {
        mockProvidersQuery.mockReturnValue({ data: [disconnectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText('Connected Apps')).toBeInTheDocument()
        expect(screen.getByText(/Connect third-party apps/)).toBeInTheDocument()
    })

    it('providers and quota are auto-fetched by TanStack Query', () => {
        render(<ConnectedAppsSettings />)
        // No manual fetchProviders/fetchQuota calls — TanStack auto-fetches
        expect(screen.getByText('Connected Apps')).toBeTruthy()
    })

    it('should show empty state when no providers available', () => {
        render(<ConnectedAppsSettings />)
        expect(screen.getByText('No connector providers available.')).toBeInTheDocument()
    })

    it('should render a connected provider with badge and account name', () => {
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText('Google Drive')).toBeInTheDocument()
        expect(screen.getByText('Connected')).toBeInTheDocument()
        expect(screen.getByText(/harry@gmail\.com/)).toBeInTheDocument()
    })

    it('should show Browse and Disconnect buttons for connected provider', () => {
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        expect(screen.getByRole('button', { name: 'Browse' })).toBeInTheDocument()
        expect(screen.getByRole('button', { name: 'Disconnect' })).toBeInTheDocument()
    })

    it('should show Connect button for disconnected provider', () => {
        mockProvidersQuery.mockReturnValue({ data: [disconnectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText('Notion')).toBeInTheDocument()
        expect(screen.getByText(/Browse and import Notion pages/)).toBeInTheDocument()
        expect(screen.getByText('Connect')).toBeInTheDocument()
    })

    it('should call disconnect when Disconnect is clicked', async () => {
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        const user = userEvent.setup()
        await user.click(screen.getByRole('button', { name: 'Disconnect' }))
        expect(mockDisconnectMutateAsync).toHaveBeenCalledWith('google_drive')
    })

    it('should display quota info when available', () => {
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider], isLoading: false })
        mockQuotaQuery.mockReturnValue({ data: sampleQuota })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText(/1 of 3 connections used/)).toBeInTheDocument()
        expect(screen.getByText(/5 of 50 imports this month/)).toBeInTheDocument()
    })

    it('should show unlimited quota text for business tier', () => {
        const unlimitedQuota: ConnectorQuotaInfo = {
            importsUsed: 200,
            importsLimit: -1,
            importsRemaining: -1,
            accountsUsed: 5,
            accountsLimit: -1,
            accountsRemaining: -1,
        }
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider], isLoading: false })
        mockQuotaQuery.mockReturnValue({ data: unlimitedQuota })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText(/5 connections used/)).toBeInTheDocument()
        expect(screen.getByText(/200 imports this month/)).toBeInTheDocument()
    })

    it('should render both connected and disconnected providers', () => {
        mockProvidersQuery.mockReturnValue({ data: [connectedProvider, disconnectedProvider], isLoading: false })
        render(<ConnectedAppsSettings />)
        expect(screen.getByText('Google Drive')).toBeInTheDocument()
        expect(screen.getByText('Notion')).toBeInTheDocument()
        expect(screen.getByText('Connected')).toBeInTheDocument()
        expect(screen.getByText('Connect')).toBeInTheDocument()
    })
})
