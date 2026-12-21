/**
 * ConnectorStatusBadge — Small visual indicator for a connector's status.
 *
 * Used in provider cards and attachment menu to show connection state.
 */

'use client'

import { Badge } from '@/components/ui/badge'

type ConnectorStatus = 'active' | 'disconnected' | 'error'

interface ConnectorStatusBadgeProps {
    status: ConnectorStatus
    className?: string
}

const STATUS_CONFIG: Record<ConnectorStatus, { label: string; variant: 'default' | 'secondary' | 'destructive' }> = {
    active: { label: 'Connected', variant: 'default' },
    disconnected: { label: 'Disconnected', variant: 'secondary' },
    error: { label: 'Error', variant: 'destructive' },
}

export function ConnectorStatusBadge({ status, className }: ConnectorStatusBadgeProps) {
    const config = STATUS_CONFIG[status] || STATUS_CONFIG.disconnected
    return (
        <Badge variant={config.variant} className={className}>
            {config.label}
        </Badge>
    )
}
