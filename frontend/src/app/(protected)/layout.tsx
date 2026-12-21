"use client"

import { useAuth } from '@/stores/auth-store'
import { useRouter, usePathname } from 'next/navigation'
import { useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'
import { PageShell } from '@/components/layouts/PageShell'
import api, { apiClient } from '@/lib/api'

export default function ProtectedLayout({
    children,
}: {
    children: React.ReactNode
}) {
    const { isAuthenticated } = useAuth()
    const router = useRouter()
    const pathname = usePathname()

    // Wait for Zustand persist to rehydrate auth state from localStorage
    const [storeReady, setStoreReady] = useState(
        useAuth.persist?.hasHydrated() ?? false
    )
    useEffect(() => {
        if (useAuth.persist?.hasHydrated()) {
            setStoreReady(true)
            return
        }
        return useAuth.persist.onFinishHydration(() => setStoreReady(true))
    }, [])

    // On mount, silently refresh the access token to start the proactive cycle.
    // Runs regardless of isAuthenticated — handles both:
    // (a) returning users whose access token expired but refresh cookie is valid
    // (b) Zustand hydration race where isAuthenticated is briefly false
    // CRITICAL: Children and redirect must NOT fire until this completes.
    const hasRefreshed = useRef(false)
    const [authReady, setAuthReady] = useState(false)
    useEffect(() => {
        if (!storeReady || hasRefreshed.current) return
        hasRefreshed.current = true

        apiClient.silentRefresh()
            .then(async (success) => {
                // If refresh succeeded but Zustand has no user (localStorage was
                // cleared or hydration race), restore from /auth/me
                if (success && !useAuth.getState().isAuthenticated) {
                    try {
                        const { data } = await api.get('/auth/me')
                        useAuth.getState().login({
                            id: data.id,
                            name: data.fullName || data.email,
                            email: data.email,
                            orgId: data.orgId || '',
                            is_superuser: data.isSuperuser || false,
                        })
                    } catch { /* will redirect below */ }
                }
            })
            .catch(() => { /* fail-open: redirect will handle it */ })
            .finally(() => setAuthReady(true))
    }, [storeReady])

    // Redirect to login ONLY after both hydration AND refresh attempt are done.
    // This prevents the Zustand hydration race where isAuthenticated is briefly
    // false before localStorage state is applied.
    useEffect(() => {
        if (storeReady && authReady && !isAuthenticated) {
            toast.error('Please log in to access this page', {
                duration: 3000,
            })
            router.replace('/login?redirect=' + encodeURIComponent(pathname))
        }
    }, [storeReady, authReady, isAuthenticated, router, pathname])

    // Before hydration, unauthenticated, or refresh in-flight: blank background
    if (!storeReady || !isAuthenticated || !authReady) {
        return <div className="h-dvh bg-background" />
    }

    return <PageShell>{children}</PageShell>
}
