'use client'

import { ErrorBoundary } from '@/components/error/ErrorBoundary'

export default function SettingsError({ error, reset }: { error: Error; reset: () => void }) {
    return <ErrorBoundary error={error} onReset={reset} />
}
