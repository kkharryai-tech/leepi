/**
 * ReportStatusBadge — User-friendly status labels for workflow reports.
 *
 * Replaces raw backend status strings with business-friendly labels.
 * Hybrid approach: outcome label + sharing signal overlay.
 */

import { CheckCircle2, XCircle, Loader2, Clock, X, Link2 } from 'lucide-react'
import { cn } from '@/lib/utils'

interface ReportStatusBadgeProps {
    status: string
    isShared?: boolean
}

interface BadgeConfig {
    label: string
    icon: React.ElementType
    className: string
}

const STATUS_MAP: Record<string, BadgeConfig> = {
    completed: {
        label: 'Done',
        icon: CheckCircle2,
        className: 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400',
    },
    failed: {
        label: 'Error',
        icon: XCircle,
        className: 'bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400',
    },
    running: {
        label: 'Processing',
        icon: Loader2,
        className: 'bg-primary/10 text-primary dark:bg-primary/20 dark:text-primary',
    },
    pending: {
        label: 'Waiting',
        icon: Clock,
        className: 'bg-muted text-muted-foreground',
    },
    cancelled: {
        label: 'Cancelled',
        icon: X,
        className: 'bg-muted text-muted-foreground',
    },
}

const DEFAULT_CONFIG: BadgeConfig = STATUS_MAP.pending

export function ReportStatusBadge({ status, isShared = false }: ReportStatusBadgeProps) {
    const config = STATUS_MAP[status] || DEFAULT_CONFIG
    const isCompleted = status === 'completed'
    const showShared = isCompleted && isShared

    const Icon = config.icon
    const label = showShared ? 'Shared' : config.label
    const isAnimated = status === 'running'

    return (
        <span
            className={cn(
                'inline-flex items-center gap-1 px-2 py-0.5 text-xs font-medium rounded-full',
                config.className,
            )}
        >
            <Icon size={12} className={isAnimated ? 'animate-spin' : ''} />
            {label}
            {showShared && <Link2 size={10} className="ml-0.5 opacity-70" />}
        </span>
    )
}
