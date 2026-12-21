/**
 * TanStack Query hooks for connector data — providers, accounts, quota.
 *
 * Replaces server state from the old connectors-store.ts Zustand store.
 */

import { useQuery } from '@tanstack/react-query'
import { queryKeys } from '@/lib/query-keys'
import { useAuth } from '@/stores/auth-store'
import {
    connectorsApi,
    type ProviderInfo,
    type ConnectedAccount,
    type ConnectorQuotaInfo,
} from '@/lib/connectors-api'

/**
 * Fetches available connector providers with connection status.
 *
 * @param enabled - Whether to fetch (default true)
 * @returns Query result with ProviderInfo[]
 */
export function useConnectorProvidersQuery(enabled = true) {
    const { isAuthenticated } = useAuth()
    return useQuery<ProviderInfo[]>({
        queryKey: queryKeys.connectors.providers(),
        queryFn: () => connectorsApi.getProviders(),
        enabled: enabled && isAuthenticated,
    })
}

/**
 * Fetches the org's connected accounts.
 *
 * @returns Query result with ConnectedAccount[]
 */
export function useConnectorAccountsQuery() {
    return useQuery<ConnectedAccount[]>({
        queryKey: queryKeys.connectors.accounts(),
        queryFn: () => connectorsApi.getAccounts(),
    })
}

/**
 * Fetches monthly connector quota usage.
 *
 * @returns Query result with ConnectorQuotaInfo
 */
export function useConnectorQuotaQuery() {
    return useQuery<ConnectorQuotaInfo>({
        queryKey: queryKeys.connectors.quota(),
        queryFn: () => connectorsApi.getQuota(),
        retry: false, // Quota fetch is non-critical
    })
}
