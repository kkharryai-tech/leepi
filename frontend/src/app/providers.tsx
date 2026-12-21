"use client"

import { useEffect } from 'react'
import { QueryClientProvider } from '@tanstack/react-query'
import { ThemeProvider } from '@/components/theme-provider'
import { Toaster } from 'sonner'
import { logger } from '@/lib/logger'
import { initSentry } from '@/lib/sentry'
import { initAnalytics } from '@/lib/analytics'
import { getQueryClient } from '@/lib/query-client'

export function Providers({ children }: { children: React.ReactNode }) {
    const queryClient = getQueryClient()

    useEffect(() => {
        initSentry()
        logger.init()
        initAnalytics()
    }, [])

    return (
        <QueryClientProvider client={queryClient}>
            <ThemeProvider defaultTheme="dark" storageKey="leepi-ui-theme">
                {children}
                <Toaster richColors closeButton position="top-right" visibleToasts={3} toastOptions={{ duration: 5000 }} />
            </ThemeProvider>
        </QueryClientProvider>
    )
}
