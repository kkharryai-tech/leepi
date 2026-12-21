/**
 * ConnectedAppsSettings — Settings > Workspace > Apps tab.
 *
 * Shows available connector providers with their connection status.
 * Admins can connect (via Nango OAuth popup) and disconnect providers.
 * Includes browse functionality and quota usage display.
 */

'use client'

import { useState } from 'react'
import { useConnectorProvidersQuery, useConnectorQuotaQuery } from '@/hooks/queries/use-connectors'
import { useMarkConnected, useDisconnectConnector } from '@/hooks/mutations/use-connector-mutations'
import { type ConnectorProvider, type ProviderInfo } from '@/lib/connectors-api'
import { ConnectorFilePicker } from '@/components/connectors/connector-file-picker'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Loader2, ExternalLink } from 'lucide-react'
import { toast } from 'sonner'
import api from '@/lib/api'
import { ConnectorLogo } from '@/components/ui/connector-logos'

const PROVIDER_META: Record<string, { color: string }> = {
    google_drive: { color: 'bg-blue-50 dark:bg-blue-950/20' },
    notion: { color: 'bg-gray-50 dark:bg-gray-950/20' },
    slack: { color: 'bg-purple-50 dark:bg-purple-950/20' },
}

export function ConnectedAppsSettings() {
    const { data: providers = [], isLoading } = useConnectorProvidersQuery()
    const { data: quota } = useConnectorQuotaQuery()
    const markConnectedMutation = useMarkConnected()
    const disconnectMutation = useDisconnectConnector()

    const [connecting, setConnecting] = useState<string | null>(null)
    const [disconnecting, setDisconnecting] = useState<string | null>(null)
    const [browseProvider, setBrowseProvider] = useState<ConnectorProvider | null>(null)

    const handleConnect = async (provider: ProviderInfo) => {
        setConnecting(provider.name)
        try {
            const nangoUrl = process.env.NEXT_PUBLIC_NANGO_URL
            if (!nangoUrl) {
                toast.error('Nango is not configured. Contact your administrator.')
                return
            }

            // Dynamic import of Nango frontend SDK (installed separately)
            // Using variable path to prevent Vite static analysis when package is not yet installed
            const nangoModule = '@nangohq/frontend'
            // eslint-disable-next-line @typescript-eslint/no-explicit-any
            const { default: Nango } = await import(/* @vite-ignore */ nangoModule) as { default: any }
            const nango = new Nango({ host: nangoUrl })

            // Get org ID for connection scoping
            const orgRes = await api.get('/tenants/organizations', { params: { page: 1 } })
            const orgs = orgRes.data?.items || []
            if (orgs.length === 0) {
                toast.error('No organization found')
                return
            }

            const integrationId = provider.name.replace(/_/g, '-')
            const connectionId = `org-${orgs[0].id}`

            const result = await nango.auth(integrationId, connectionId)

            await markConnectedMutation.mutateAsync({
                provider: provider.name as ConnectorProvider,
                nangoConnectionId: result.connectionId || connectionId,
                nangoIntegrationId: integrationId,
                providerAccountName: result.providerConfigKey || provider.displayName,
            })
        } catch (err) {
            if (err instanceof Error && err.message !== 'Connection cancelled') {
                toast.error(err.message || 'Connection failed')
            }
        } finally {
            setConnecting(null)
        }
    }

    const handleDisconnect = async (providerName: string) => {
        setDisconnecting(providerName)
        try {
            await disconnectMutation.mutateAsync(providerName as ConnectorProvider)
        } finally {
            setDisconnecting(null)
        }
    }

    if (isLoading && providers.length === 0) {
        return (
            <div className="flex items-center justify-center py-20">
                <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
            </div>
        )
    }

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold text-foreground">Connected Apps</h2>
                <p className="text-muted-foreground mt-1">
                    Connect third-party apps to import content into your knowledge base.
                </p>
            </div>

            {providers.length === 0 && !isLoading && (
                <div className="text-center py-12 text-muted-foreground">
                    <p>No connector providers available.</p>
                    <p className="text-sm mt-1">Enable connectors in your server configuration.</p>
                </div>
            )}

            <div className="space-y-3">
                {providers.map((provider) => {
                    const meta = PROVIDER_META[provider.name] || { color: 'bg-muted' }
                    const isConnecting = connecting === provider.name
                    const isDisconnecting = disconnecting === provider.name

                    return (
                        <div
                            key={provider.name}
                            className="border border-border rounded-xl p-4 flex items-center gap-4"
                        >
                            <div className={`w-10 h-10 rounded-lg ${meta.color} flex items-center justify-center shrink-0`}>
                                <ConnectorLogo provider={provider.name} size={22} />
                            </div>

                            <div className="flex-1 min-w-0">
                                <div className="flex items-center gap-2">
                                    <span className="font-medium text-foreground">
                                        {provider.displayName}
                                    </span>
                                    {provider.connected && (
                                        <Badge variant="default" className="text-xs">Connected</Badge>
                                    )}
                                </div>
                                {provider.connected && provider.account ? (
                                    <p className="text-sm text-muted-foreground mt-0.5">
                                        {provider.account.providerAccountName}
                                        {provider.account.lastImportAt && (
                                            <> &middot; Last import: {new Date(provider.account.lastImportAt).toLocaleDateString()}</>
                                        )}
                                    </p>
                                ) : (
                                    <p className="text-sm text-muted-foreground mt-0.5">
                                        {provider.description}
                                    </p>
                                )}
                            </div>

                            <div className="flex items-center gap-2 shrink-0">
                                {provider.connected ? (
                                    <>
                                        {provider.supportsBrowse && (
                                            <Button
                                                variant="outline"
                                                size="sm"
                                                onClick={() => setBrowseProvider(provider.name as ConnectorProvider)}
                                            >
                                                Browse
                                            </Button>
                                        )}
                                        <Button
                                            variant="ghost"
                                            size="sm"
                                            onClick={() => handleDisconnect(provider.name)}
                                            disabled={isDisconnecting}
                                            className="text-destructive hover:text-destructive"
                                        >
                                            {isDisconnecting ? (
                                                <Loader2 className="h-4 w-4 animate-spin" />
                                            ) : (
                                                'Disconnect'
                                            )}
                                        </Button>
                                    </>
                                ) : (
                                    <Button
                                        size="sm"
                                        onClick={() => handleConnect(provider)}
                                        disabled={isConnecting}
                                    >
                                        {isConnecting ? (
                                            <span className="flex items-center gap-2">
                                                <Loader2 className="h-4 w-4 animate-spin" />
                                                Connecting...
                                            </span>
                                        ) : (
                                            <>Connect <ExternalLink className="ml-1 h-3.5 w-3.5" /></>
                                        )}
                                    </Button>
                                )}
                            </div>
                        </div>
                    )
                })}
            </div>

            {/* Quota usage */}
            {quota && (
                <div className="border-t border-border pt-4 mt-6">
                    <p className="text-sm text-muted-foreground">
                        {quota.accountsLimit === -1 ? (
                            <>{quota.accountsUsed} connections used</>
                        ) : (
                            <>{quota.accountsUsed} of {quota.accountsLimit} connections used</>
                        )}
                        {' \u00B7 '}
                        {quota.importsLimit === -1 ? (
                            <>{quota.importsUsed} imports this month</>
                        ) : (
                            <>{quota.importsUsed} of {quota.importsLimit} imports this month</>
                        )}
                    </p>
                </div>
            )}

            {/* File picker modal */}
            {browseProvider && (
                <ConnectorFilePicker
                    provider={browseProvider}
                    open={!!browseProvider}
                    onOpenChange={(open) => { if (!open) setBrowseProvider(null) }}
                />
            )}
        </div>
    )
}
