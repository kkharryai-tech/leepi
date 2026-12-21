/**
 * Sentry error tracking — client-side only.
 *
 * All functions are no-ops when NEXT_PUBLIC_SENTRY_DSN is not set,
 * ensuring zero impact on local development. Server-side errors
 * are captured by the backend Sentry SDK (FastAPI integration).
 */

const SENTRY_DSN = process.env.NEXT_PUBLIC_SENTRY_DSN || ''

let Sentry: typeof import('@sentry/browser') | null = null

function isEnabled(): boolean {
    return typeof window !== 'undefined' && SENTRY_DSN.length > 0
}

/**
 * Initialize Sentry. Call once on app mount.
 * No-op if NEXT_PUBLIC_SENTRY_DSN is not set.
 */
export async function initSentry(): Promise<void> {
    if (!isEnabled()) return

    try {
        Sentry = await import('@sentry/browser')
        Sentry.init({
            dsn: SENTRY_DSN,
            environment: process.env.NODE_ENV,
            tracesSampleRate: 0.1,
            replaysOnErrorSampleRate: 1.0,
            replaysSessionSampleRate: 0.0,
            sendDefaultPii: false,
        })
    } catch {
        // @sentry/browser not installed — skip silently
    }
}

/**
 * Set user context in Sentry for error attribution.
 */
export function setSentryUser(userId: string, orgId: string): void {
    Sentry?.setUser({ id: userId, orgId })
}

/**
 * Clear user context on logout.
 */
export function clearSentryUser(): void {
    Sentry?.setUser(null)
}

/**
 * Capture an exception in Sentry with optional context.
 */
export function captureException(error: unknown, context?: Record<string, any>): void {
    if (!Sentry) return
    Sentry.captureException(error, context ? { extra: context } : undefined)
}
