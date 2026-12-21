"use client"

import { useState, useEffect, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import Link from 'next/link'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import * as z from 'zod'
import { useAuth } from '@/stores/auth-store'
import api, { apiClient } from '@/lib/api'
import { getErrorMessage } from '@/lib/error-utils'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { PasswordInput } from '@/components/ui/password-input'
import { trackEvent } from '@/lib/analytics'
import { toast } from 'sonner'

/** Validate redirect URL is a safe relative path (prevents open redirect). */
function getSafeRedirect(url: string | null): string {
    if (!url || !url.startsWith('/') || url.startsWith('//')) return '/chat'
    return url
}

const loginSchema = z.object({
    email: z.string().email({ message: "Invalid email address" }),
    password: z.string().min(1, { message: "Password is required" }),
})

type LoginFormValues = z.infer<typeof loginSchema>

const SAVED_CREDENTIALS_KEY = 'saved-login-credentials'

function LoginForm() {
    const router = useRouter()
    const searchParams = useSearchParams()
    const login = useAuth((state) => state.login)
    const isNewUser = searchParams.get('registered') === 'true'
    const [isLoading, setIsLoading] = useState(false)
    const [rememberMe, setRememberMe] = useState(false)

    const {
        register,
        handleSubmit,
        formState: { errors },
        setValue,
    } = useForm<LoginFormValues>({
        resolver: zodResolver(loginSchema),
    })

    // Load saved credentials on mount
    useEffect(() => {
        const saved = localStorage.getItem(SAVED_CREDENTIALS_KEY)
        if (saved) {
            try {
                const { email } = JSON.parse(saved)
                if (email) setValue('email', email)
                setRememberMe(true)
            } catch {
                localStorage.removeItem(SAVED_CREDENTIALS_KEY)
            }
        }
    }, [setValue])

    const onSubmit = async (data: LoginFormValues) => {
        setIsLoading(true)
        try {
            // Login — backend sets access_token as httpOnly cookie automatically
            const loginRes = await api.post('/auth/login', data)
            // Start proactive refresh cycle based on token lifetime
            const expiresIn = loginRes.data?.expiresIn
            if (expiresIn) apiClient.scheduleProactiveRefresh(expiresIn)

            // Save email only for "remember me" — never store passwords in localStorage
            if (rememberMe) {
                localStorage.setItem(SAVED_CREDENTIALS_KEY, JSON.stringify({
                    email: data.email,
                }))
            } else {
                localStorage.removeItem(SAVED_CREDENTIALS_KEY)
            }

            // Fetch user info — httpOnly cookie sent automatically via withCredentials
            const userResponse = await api.get('/auth/me')
            const user = userResponse.data

            login({
                id: user.id,
                name: user.fullName || user.email,
                email: user.email,
                orgId: user.orgId || '',
                is_superuser: user.isSuperuser || false,
            })
            trackEvent('login_completed')
            toast.success(isNewUser ? 'Welcome to Leepi!' : 'Welcome back!')
            const redirect = getSafeRedirect(searchParams.get('redirect'))
            router.push(redirect)
        } catch (error: any) {
            toast.error(getErrorMessage(error, 'Something went wrong'))
        } finally {
            setIsLoading(false)
        }
    }

    const anyLoading = isLoading

    return (
        <Card className="w-full border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
            <CardHeader>
                <CardTitle>{isNewUser ? 'Account created' : 'Welcome back'}</CardTitle>
                <CardDescription>
                    {isNewUser ? 'Sign in with your new account to get started' : 'Enter your email to sign in to your account'}
                </CardDescription>
            </CardHeader>
            <form onSubmit={handleSubmit(onSubmit)}>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <Label htmlFor="email">Email</Label>
                        <Input
                            id="email"
                            type="email"
                            placeholder="m@example.com"
                            disabled={anyLoading}
                            {...register('email')}
                        />
                        {errors.email && (
                            <p className="text-sm text-destructive">{errors.email.message}</p>
                        )}
                    </div>
                    <div className="space-y-2">
                        <div className="flex items-center justify-between">
                            <Label htmlFor="password">Password</Label>
                            <Link
                                href="/forgot-password"
                                className="text-xs text-muted-foreground hover:text-primary transition-colors"
                                tabIndex={-1}
                            >
                                Forgot password?
                            </Link>
                        </div>
                        <PasswordInput
                            id="password"
                            disabled={anyLoading}
                            {...register('password')}
                        />
                        {errors.password && (
                            <p className="text-sm text-destructive">{errors.password.message}</p>
                        )}
                    </div>
                    <div className="flex items-center space-x-2">
                        <Checkbox
                            id="remember"
                            checked={rememberMe}
                            onCheckedChange={(checked) => setRememberMe(checked === true)}
                        />
                        <Label htmlFor="remember" className="text-sm font-normal cursor-pointer">
                            Remember me
                        </Label>
                    </div>
                </CardContent>
                <CardFooter className="flex flex-col gap-4">
                    <Button className="w-full min-h-[48px]" type="submit" disabled={anyLoading}>
                        {isLoading ? "Signing in..." : "Sign in"}
                    </Button>
                    <p className="text-sm text-muted-foreground text-center">
                        Don't have an account?{" "}
                        <Link href="/register" className="text-primary underline-offset-4 hover:underline">
                            Sign up
                        </Link>
                    </p>
                </CardFooter>
            </form>
        </Card>
    )
}

export default function LoginPage() {
    return (
        <Suspense>
            <LoginForm />
        </Suspense>
    )
}
