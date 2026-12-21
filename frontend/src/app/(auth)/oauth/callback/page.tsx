"use client"

import { useEffect, useState, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { useAuth } from '@/stores/auth-store'
import api from '@/lib/api'
import { getErrorMessage } from '@/lib/error-utils'
import { Card, CardContent } from '@/components/ui/card'
import { Loader2 } from 'lucide-react'
import { toast } from 'sonner'

/** Validate redirect URL is a safe relative path (prevents open redirect). */
function getSafeRedirect(url: string | null): string {
    if (!url || !url.startsWith('/') || url.startsWith('//')) return '/chat'
    return url
}

function OAuthCallbackContent() {
    const router = useRouter()
    const searchParams = useSearchParams()
    const login = useAuth((state) => state.login)
    const [error, setError] = useState<string | null>(null)

    useEffect(() => {
        async function completeAuth() {
            try {
                // Check for error from OAuth provider
                const oauthError = searchParams.get('error')
                if (oauthError) {
                    throw new Error(searchParams.get('error_description') || 'Authentication was cancelled')
                }

                // Fetch user info — httpOnly cookies are already set by the backend callback redirect
                const { data: user } = await api.get('/auth/me')

                login({
                    id: user.id,
                    name: user.fullName || user.email,
                    email: user.email,
                    orgId: user.orgId || '',
                    is_superuser: user.isSuperuser || false,
                })

                toast.success('Welcome!')
                const redirect = getSafeRedirect(searchParams.get('redirect'))
                router.push(redirect)
            } catch (err: any) {
                const message = getErrorMessage(err, 'Authentication failed')
                setError(message)
                toast.error(message)
                // Redirect to login after a brief delay
                setTimeout(() => router.push('/login'), 2000)
            }
        }

        completeAuth()
    }, [searchParams, login, router])

    return (
        <Card className="w-full border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
            <CardContent className="flex flex-col items-center justify-center py-12 gap-3">
                {error ? (
                    <p className="text-sm text-destructive text-center">{error}</p>
                ) : (
                    <>
                        <Loader2 className="h-6 w-6 animate-spin text-primary" />
                        <p className="text-sm text-muted-foreground">Signing you in...</p>
                    </>
                )}
            </CardContent>
        </Card>
    )
}

export default function OAuthCallbackPage() {
    return (
        <Suspense>
            <OAuthCallbackContent />
        </Suspense>
    )
}
