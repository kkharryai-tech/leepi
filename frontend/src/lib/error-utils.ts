/** Safely extract error message — handles Pydantic validation error arrays */
export function getErrorMessage(error: any, fallback: string = 'An unexpected error occurred'): string {
    const detail = error?.response?.data?.detail
    if (typeof detail === 'string') return detail
    if (Array.isArray(detail) && detail.length > 0) {
        return detail.map((d: any) => d.msg || String(d)).join('; ')
    }
    if (error instanceof Error && error.message) return error.message
    return fallback
}

/** Check if an API error is a tier-limit / upgrade-required error (HTTP 402 + error_code) */
export function isTierLimitError(error: any): boolean {
    return (
        error?.response?.status === 402 &&
        error?.response?.data?.error_code === 'TIER_LIMIT'
    )
}

/** Extract tier-limit details from an API error response */
export function getTierLimitInfo(error: any): {
    message: string
    requiredTier: string | null
    feature: string | null
} {
    const data = error?.response?.data
    return {
        message: data?.detail ?? 'This feature requires a plan upgrade.',
        requiredTier: data?.required_tier ?? null,
        feature: data?.feature ?? null,
    }
}

const TIER_DISPLAY_NAMES: Record<string, string> = {
    starter: 'Starter ($15/mo)',
    pro: 'Pro ($49/mo)',
    business: 'Business ($199/mo)',
}

/** Get a display-friendly tier name for upgrade CTAs */
export function getTierDisplayName(tier: string | null): string {
    if (!tier) return 'a higher plan'
    return TIER_DISPLAY_NAMES[tier] ?? tier
}
