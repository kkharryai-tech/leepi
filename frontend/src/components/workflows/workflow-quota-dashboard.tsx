'use client'

/**
 * Workflow quota usage dashboard widget.
 *
 * Displays a compact progress bar with usage count and month label.
 * Color-coded: blue (normal), yellow (low <=10%), red (exhausted).
 * Shows an upgrade CTA when quota is exhausted.
 *
 * Placed on the workflows listing page header next to the title.
 */

interface WorkflowQuotaDashboardProps {
    remaining: number
    limit: number
    used: number
    month: string
}

/**
 * Format a YYYY-MM string into a human-readable month label.
 * Falls back to raw string if parsing fails.
 */
function formatMonth(month: string): string {
    if (!month) return ''
    try {
        // Parse YYYY-MM manually to avoid UTC midnight timezone shift
        const [yearStr, monthStr] = month.split('-')
        const year = parseInt(yearStr, 10)
        const monthNum = parseInt(monthStr, 10)
        if (isNaN(year) || isNaN(monthNum)) return month
        // Month is 0-indexed in Date constructor — uses local timezone
        return new Date(year, monthNum - 1, 1).toLocaleDateString('en-US', {
            month: 'long',
            year: 'numeric',
        })
    } catch {
        return month
    }
}

export function WorkflowQuotaDashboard({
    remaining,
    limit,
    used,
    month,
}: WorkflowQuotaDashboardProps) {
    // Unlimited tier — simplified display
    if (limit === -1) {
        return (
            <div className="rounded-lg border border-border bg-muted p-3 min-w-0 sm:min-w-[200px] w-full sm:w-auto">
                <span className="text-sm font-medium text-green-600 dark:text-green-400">
                    Unlimited workflows
                </span>
            </div>
        )
    }

    const percentage = limit > 0 ? Math.round((used / limit) * 100) : 0
    const isLow = remaining > 0 && remaining <= Math.ceil(limit * 0.1)
    const isExhausted = remaining <= 0

    // Determine progress bar color based on usage state
    const barColor = isExhausted
        ? 'bg-red-500'
        : isLow
            ? 'bg-yellow-500'
            : 'bg-primary'

    const monthLabel = formatMonth(month)

    return (
        <div className="rounded-lg border border-border bg-muted p-3 min-w-0 sm:min-w-[200px] w-full sm:w-auto">
            <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-medium text-foreground">
                    Workflow Usage
                </span>
                {monthLabel && (
                    <span className="text-xs text-muted-foreground">
                        {monthLabel}
                    </span>
                )}
            </div>

            {/* Progress bar */}
            <div className="flex items-center gap-3">
                <div className="flex-1 h-2 bg-muted-foreground/20 rounded-full overflow-hidden">
                    <div
                        className={`h-full rounded-full transition-all duration-300 ${barColor}`}
                        style={{ width: `${Math.min(percentage, 100)}%` }}
                        role="progressbar"
                        aria-valuenow={used}
                        aria-valuemin={0}
                        aria-valuemax={limit}
                    />
                </div>
                <span className="text-xs font-medium text-foreground whitespace-nowrap">
                    {used}/{limit}
                </span>
            </div>

            {/* Remaining text */}
            <p className="mt-1.5 text-xs text-muted-foreground">
                {isExhausted
                    ? 'No reports remaining this month'
                    : `${remaining} report${remaining !== 1 ? 's' : ''} remaining`}
            </p>

            {/* Upgrade CTA when exhausted */}
            {isExhausted && (
                <a
                    href="/settings"
                    className="mt-2 inline-block text-xs font-medium text-primary hover:text-primary/80"
                >
                    Upgrade plan for more reports &rarr;
                </a>
            )}
        </div>
    )
}
