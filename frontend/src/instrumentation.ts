/**
 * Next.js instrumentation hook.
 *
 * Client-side Sentry is initialized via providers.tsx → @sentry/browser.
 * Server-side errors are captured by the backend Sentry SDK (FastAPI).
 *
 * @see https://nextjs.org/docs/app/building-your-application/optimizing/instrumentation
 */

export async function register() {
    // Intentionally empty — Sentry init moved to client-side providers.tsx
}
