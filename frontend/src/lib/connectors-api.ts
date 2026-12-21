/**
 * API client for the Connectors module (third-party app integrations).
 *
 * Endpoints:
 * - GET  /connectors/providers — list available providers + connection status
 * - GET  /connectors/accounts — list org's connected accounts
 * - POST /connectors/{provider}/connected — save connection after Nango OAuth
 * - DELETE /connectors/accounts/{provider} — disconnect provider
 * - GET  /connectors/{provider}/browse — browse files/pages/channels
 * - POST /connectors/{provider}/import — import items into knowledge base
 * - GET  /connectors/quota — monthly quota usage
 */

import api from '@/lib/api'

export type ConnectorProvider = 'google_drive' | 'notion' | 'slack'

export interface ProviderInfo {
    name: string
    displayName: string
    icon: string
    description: string
    supportsBrowse: boolean
    supportsSend: boolean
    connected: boolean
    account: ConnectedAccount | null
}

export interface ConnectedAccount {
    id: string
    provider: string
    providerAccountName: string
    status: string
    lastImportAt: string | null
    createdAt: string | null
}

export interface BrowseItem {
    id: string
    name: string
    mimeType: string | null
    sizeBytes: number | null
    isFolder: boolean
    modifiedAt: string | null
    iconUrl: string | null
}

export interface BrowseResult {
    items: BrowseItem[]
    nextPageToken: string | null
    totalCount: number | null
}

export interface ImportResult {
    importedCount: number
    documentIds: string[]
    errors: string[]
}

export interface ConnectorQuotaInfo {
    importsUsed: number
    importsLimit: number
    importsRemaining: number
    accountsUsed: number
    accountsLimit: number
    accountsRemaining: number
}

export const connectorsApi = {
    /** List available providers with connection status for the org. */
    getProviders: async (): Promise<ProviderInfo[]> => {
        const response = await api.get('/connectors/providers')
        return response.data as ProviderInfo[]
    },

    /** List org's connected accounts. */
    getAccounts: async (): Promise<ConnectedAccount[]> => {
        const response = await api.get('/connectors/accounts')
        return response.data as ConnectedAccount[]
    },

    /** Save connection mapping after Nango OAuth completes. */
    markConnected: async (
        provider: ConnectorProvider,
        nangoConnectionId: string,
        nangoIntegrationId: string,
        providerAccountName: string,
    ): Promise<ConnectedAccount> => {
        const response = await api.post(`/connectors/${provider}/connected`, {
            nangoConnectionId,
            nangoIntegrationId,
            providerAccountName,
        })
        return response.data as ConnectedAccount
    },

    /** Disconnect a provider (admin only). */
    disconnect: async (provider: ConnectorProvider): Promise<void> => {
        await api.delete(`/connectors/accounts/${provider}`)
    },

    /** Browse files/pages/channels from a connected provider. */
    browse: async (
        provider: ConnectorProvider,
        params?: { query?: string; folderId?: string; pageToken?: string; pageSize?: number },
    ): Promise<BrowseResult> => {
        const response = await api.get(`/connectors/${provider}/browse`, { params })
        return response.data as BrowseResult
    },

    /** Import items from a provider into the knowledge base. */
    importItems: async (
        provider: ConnectorProvider,
        itemIds: string[],
    ): Promise<ImportResult> => {
        const response = await api.post(`/connectors/${provider}/import`, {
            itemIds,
        }, { timeout: 120000 }) // 2 min for large imports
        return response.data as ImportResult
    },

    /** Get monthly connector quota usage. */
    getQuota: async (): Promise<ConnectorQuotaInfo> => {
        const response = await api.get('/connectors/quota')
        return response.data as ConnectorQuotaInfo
    },
}
