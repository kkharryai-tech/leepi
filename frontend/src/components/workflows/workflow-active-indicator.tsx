'use client'

/**
 * Active workflow execution slot indicator.
 *
 * Shows a pulsing green dot when a workflow is running, gray when idle.
 * For tiers with >1 concurrent slot, displays "X of Y slots in use".
 *
 * Note: Only tracks local session state (the isExecuting flag from Zustand).
 * The backend enforces the real concurrency limit via asyncio.Semaphore.
 */

/** Concurrency limits per tier — mirrors backend WORKFLOW_CONCURRENCY_LIMITS */
const CONCURRENCY_LIMITS: Record<string, number> = {
    free: 1,
    starter: 2,
    pro: 5,
    business: 10,
}

interface WorkflowActiveIndicatorProps {
    /** Whether a workflow is currently executing in this session */
    isExecuting: boolean
    /** Monthly quota limit — used to infer the user's tier */
    quotaLimit: number
}

/**
 * Infer tier name from monthly quota limit.
 * Avoids needing tier info in the auth store.
 */
export function inferTierFromQuotaLimit(quotaLimit: number): string {
    if (quotaLimit === -1) return 'business'
    if (quotaLimit >= 500) return 'pro'
    if (quotaLimit >= 50) return 'starter'
    return 'free'
}

export function WorkflowActiveIndicator({
    isExecuting,
    quotaLimit,
}: WorkflowActiveIndicatorProps) {
    const tier = inferTierFromQuotaLimit(quotaLimit)
    const maxConcurrent = CONCURRENCY_LIMITS[tier] ?? 1
    const activeCount = isExecuting ? 1 : 0

    const dotClass = isExecuting
        ? 'bg-green-500 animate-pulse'
        : 'bg-gray-300 dark:bg-gray-600'

    if (maxConcurrent <= 1) {
        // Free tier — simple running/idle indicator
        return (
            <div className="flex items-center gap-2 text-xs" role="status">
                <span className={`w-2 h-2 rounded-full ${dotClass}`} />
                <span className="text-muted-foreground">
                    {isExecuting ? '1 workflow running' : 'No active workflows'}
                </span>
            </div>
        )
    }

    // Higher tiers — show slots
    return (
        <div className="flex items-center gap-2 text-xs" role="status">
            <span className={`w-2 h-2 rounded-full ${dotClass}`} />
            <span className="text-muted-foreground">
                {activeCount} of {maxConcurrent} slots in use
            </span>
        </div>
    )
}
