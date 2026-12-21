'use client'

import { ErrorBoundary } from '@/components/error/ErrorBoundary'

export default function DocumentsError({ error, reset }: { error: Error; reset: () => void }) {
    return <ErrorBoundary error={error} onReset={reset} />
}
