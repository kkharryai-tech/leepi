/**
 * TanStack Query mutation hooks for connector operations — connect, disconnect,
 * browse, import.
 */

import { useMutation, useQueryClient } from '@tanstack/react-query'
import { queryKeys } from '@/lib/query-keys'
import {
    connectorsApi,
    type ConnectorProvider,
    type ConnectedAccount,
    type BrowseResult,
    type ImportResult,
} from '@/lib/connectors-api'
import { toast } from 'sonner'
import { getErrorMessage } from '@/lib/error-utils'
import { trackEvent } from '@/lib/analytics'

/**
 * Marks a provider as connected after Nango OAuth completes.
 * Invalidates providers, accounts, and quota queries on success.
 */
export function useMarkConnected() {
    const queryClient = useQueryClient()
    return useMutation<
        ConnectedAccount,
        Error,
        {
            provider: ConnectorProvider
            nangoConnectionId: string
            nangoIntegrationId: string
            providerAccountName: string
        }
    >({
        mutationFn: async ({ provider, nangoConnectionId, nangoIntegrationId, providerAccountName }) => {
            return connectorsApi.markConnected(provider, nangoConnectionId, nangoIntegrationId, providerAccountName)
        },
        onSuccess: (_data, { provider, providerAccountName }) => {
            trackEvent('connector_linked', { provider })
            toast.success(`${providerAccountName} connected successfully`)
            queryClient.invalidateQueries({ queryKey: queryKeys.connectors.all })
        },
        onError: (err) => {
            toast.error(`Failed to connect: ${getErrorMessage(err)}`)
        },
    })
}

/**
 * Disconnects a connector provider.
 * Invalidates providers, accounts, and quota queries on success.
 */
export function useDisconnectConnector() {
    const queryClient = useQueryClient()
    return useMutation<void, Error, ConnectorProvider>({
        mutationFn: async (provider) => {
            await connectorsApi.disconnect(provider)
        },
        onSuccess: () => {
            toast.success('App disconnected')
            queryClient.invalidateQueries({ queryKey: queryKeys.connectors.all })
        },
        onError: (err) => {
            toast.error(`Failed to disconnect: ${getErrorMessage(err)}`)
        },
    })
}

/**
 * Browses files/pages/channels from a connected provider.
 * Result available via `mutation.data`.
 */
export function useBrowseConnector() {
    return useMutation<
        BrowseResult,
        Error,
        { provider: ConnectorProvider; query?: string; folderId?: string; pageToken?: string }
    >({
        mutationFn: async ({ provider, query, folderId, pageToken }) => {
            return connectorsApi.browse(provider, { query, folderId, pageToken })
        },
        onError: (err) => {
            toast.error(`Browse failed: ${getErrorMessage(err)}`)
        },
    })
}

/**
 * Imports items from a provider into the knowledge base.
 * Invalidates quota query on success.
 *
 * @returns Mutation where data is ImportResult
 */
export function useImportConnectorItems() {
    const queryClient = useQueryClient()
    return useMutation<ImportResult, Error, { provider: ConnectorProvider; itemIds: string[] }>({
        mutationFn: async ({ provider, itemIds }) => {
            return connectorsApi.importItems(provider, itemIds)
        },
        onSuccess: (result) => {
            if (result.errors.length > 0) {
                toast.warning(`Imported ${result.importedCount} items with ${result.errors.length} errors`)
            } else {
                toast.success(`Imported ${result.importedCount} items`)
            }
            queryClient.invalidateQueries({ queryKey: queryKeys.connectors.quota() })
        },
        onError: (err) => {
            toast.error(`Import failed: ${getErrorMessage(err)}`)
        },
    })
}
