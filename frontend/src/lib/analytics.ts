/**
 * Analytics integration — PostHog + GA4.
 *
 * All functions are no-ops when NEXT_PUBLIC_POSTHOG_KEY is not set,
 * ensuring zero impact on local development.
 */
import posthog from 'posthog-js'

declare global {
    interface Window {
        gtag?: (...args: any[]) => void
    }
}

const POSTHOG_KEY = process.env.NEXT_PUBLIC_POSTHOG_KEY || ''

function isEnabled(): boolean {
    return typeof window !== 'undefined' && POSTHOG_KEY.length > 0
}

/**
 * Initialize PostHog. Call once on app mount.
 * No-op if NEXT_PUBLIC_POSTHOG_KEY is not set.
 */
export function initAnalytics(): void {
    if (!isEnabled()) return

    posthog.init(POSTHOG_KEY, {
        api_host: 'https://us.i.posthog.com',
        person_profiles: 'identified_only',
        capture_pageview: true,
        capture_pageleave: true,
    })
}

/**
 * Identify the current user in PostHog.
 *
 * @param userId - Unique user ID
 * @param properties - Optional properties (email, orgId, tier, etc.)
 */
export function identifyUser(userId: string, properties?: Record<string, any>): void {
    if (!isEnabled()) return
    posthog.identify(userId, properties)
}

/**
 * Track a named event in both PostHog and GA4.
 *
 * @param event - Event name (e.g. 'document_uploaded')
 * @param properties - Optional event properties
 */
export function trackEvent(event: string, properties?: Record<string, any>): void {
    if (!isEnabled()) return
    posthog.capture(event, properties)
    window.gtag?.('event', event, properties)
}

/**
 * Reset analytics state on logout. Clears PostHog identity.
 */
export function resetAnalytics(): void {
    if (!isEnabled()) return
    posthog.reset()
}
