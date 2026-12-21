'use client'

interface WorkflowQuotaBadgeProps {
    remaining: number
    limit: number
}

export function WorkflowQuotaBadge({ remaining, limit }: WorkflowQuotaBadgeProps) {
    if (limit === -1) {
        return (
            <span className="px-2 py-1 text-xs font-medium rounded-full bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400">
                Unlimited
            </span>
        )
    }

    const isLow = remaining <= Math.ceil(limit * 0.1)
    const isExhausted = remaining <= 0

    if (isExhausted) {
        return (
            <span className="px-2 py-1 text-xs font-medium rounded-full bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400" role="status">
                Quota exhausted
            </span>
        )
    }

    if (isLow) {
        return (
            <span className="px-2 py-1 text-xs font-medium rounded-full bg-yellow-100 text-yellow-700 dark:bg-yellow-900/30 dark:text-yellow-400" role="status">
                {remaining}/{limit} remaining
            </span>
        )
    }

    return (
        <span className="px-2 py-1 text-xs font-medium rounded-full bg-muted text-muted-foreground" role="status">
            {remaining}/{limit} remaining
        </span>
    )
}
