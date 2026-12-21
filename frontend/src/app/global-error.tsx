'use client'

import { useEffect } from 'react'
import { captureException } from '@/lib/sentry'

/**
 * Global error boundary — catches errors in root layout.tsx.
 * Cannot use shared components (layout may be broken), so renders standalone HTML.
 */
export default function GlobalError({ error, reset }: { error: Error; reset: () => void }) {
    useEffect(() => {
        captureException(error)
    }, [error])

    return (
        <html lang="en">
            <body>
                <div style={{
                    display: 'flex',
                    minHeight: '100vh',
                    alignItems: 'center',
                    justifyContent: 'center',
                    padding: '1rem',
                    fontFamily: 'system-ui, sans-serif',
                    backgroundColor: '#fafafa',
                }}>
                    <div style={{
                        maxWidth: '28rem',
                        width: '100%',
                        border: '1px solid #e5e7eb',
                        borderRadius: '0.5rem',
                        padding: '2rem',
                        backgroundColor: 'white',
                    }}>
                        <h2 style={{ margin: '0 0 0.5rem', fontSize: '1.25rem', color: '#dc2626' }}>
                            Something went wrong
                        </h2>
                        <p style={{ margin: '0 0 1.5rem', fontSize: '0.875rem', color: '#6b7280' }}>
                            An unexpected error occurred. Please try reloading the page.
                        </p>
                        {process.env.NODE_ENV === 'development' && (
                            <pre style={{
                                fontSize: '0.75rem',
                                backgroundColor: '#f3f4f6',
                                padding: '0.75rem',
                                borderRadius: '0.375rem',
                                overflow: 'auto',
                                maxHeight: '10rem',
                                marginBottom: '1rem',
                            }}>
                                {error.message}
                            </pre>
                        )}
                        <div style={{ display: 'flex', gap: '0.5rem' }}>
                            <button
                                onClick={reset}
                                style={{
                                    flex: 1,
                                    padding: '0.5rem 1rem',
                                    backgroundColor: '#f97316',
                                    color: 'white',
                                    border: 'none',
                                    borderRadius: '0.375rem',
                                    cursor: 'pointer',
                                    fontSize: '0.875rem',
                                }}
                            >
                                Try again
                            </button>
                            <button
                                onClick={() => window.location.href = '/'}
                                style={{
                                    flex: 1,
                                    padding: '0.5rem 1rem',
                                    backgroundColor: 'white',
                                    color: '#374151',
                                    border: '1px solid #d1d5db',
                                    borderRadius: '0.375rem',
                                    cursor: 'pointer',
                                    fontSize: '0.875rem',
                                }}
                            >
                                Go home
                            </button>
                        </div>
                    </div>
                </div>
            </body>
        </html>
    )
}
