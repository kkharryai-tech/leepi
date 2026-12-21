"use client"

import { useState, Suspense } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import Link from 'next/link'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import * as z from 'zod'
import api from '@/lib/api'
import { getErrorMessage } from '@/lib/error-utils'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { PasswordInput } from '@/components/ui/password-input'
import { PasswordStrength } from '@/components/ui/password-strength'
import { ArrowLeft } from 'lucide-react'
import { toast } from 'sonner'

const resetPasswordSchema = z.object({
    password: z.string()
        .min(8, { message: "Password must be at least 8 characters" })
        .regex(/[a-z]/, { message: "Password must contain at least one lowercase letter" })
        .regex(/[A-Z]/, { message: "Password must contain at least one uppercase letter" })
        .regex(/\d/, { message: "Password must contain at least one digit" })
        .regex(/[@$!%*?&]/, { message: "Password must contain at least one special character (@$!%*?&)" }),
    confirmPassword: z.string(),
}).refine((data) => data.password === data.confirmPassword, {
    message: "Passwords don't match",
    path: ['confirmPassword'],
})

type ResetPasswordValues = z.infer<typeof resetPasswordSchema>

function ResetPasswordForm() {
    const router = useRouter()
    const searchParams = useSearchParams()
    const token = searchParams.get('token')
    const [isLoading, setIsLoading] = useState(false)
    const [passwordValue, setPasswordValue] = useState('')

    const {
        register,
        handleSubmit,
        formState: { errors },
    } = useForm<ResetPasswordValues>({
        resolver: zodResolver(resetPasswordSchema),
    })

    const onSubmit = async (data: ResetPasswordValues) => {
        if (!token) {
            toast.error('Invalid reset link')
            return
        }

        setIsLoading(true)
        try {
            await api.post('/auth/password/reset/verify', {
                token,
                new_password: data.password,
            })
            toast.success('Password reset successfully! Please sign in.')
            router.push('/login')
        } catch (error: any) {
            toast.error(getErrorMessage(error, 'Failed to reset password'))
        } finally {
            setIsLoading(false)
        }
    }

    if (!token) {
        return (
            <Card className="w-full border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
                <CardHeader className="text-center">
                    <CardTitle>Invalid reset link</CardTitle>
                    <CardDescription>
                        This password reset link is invalid or has expired.
                    </CardDescription>
                </CardHeader>
                <CardFooter>
                    <Link href="/forgot-password" className="w-full">
                        <Button variant="outline" className="w-full">
                            Request a new link
                        </Button>
                    </Link>
                </CardFooter>
            </Card>
        )
    }

    const passwordRegister = register('password', {
        onChange: (e) => setPasswordValue(e.target.value),
    })

    return (
        <Card className="w-full border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
            <CardHeader>
                <CardTitle>Set new password</CardTitle>
                <CardDescription>
                    Enter your new password below
                </CardDescription>
            </CardHeader>
            <form onSubmit={handleSubmit(onSubmit)}>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <Label htmlFor="password">New Password</Label>
                        <PasswordInput
                            id="password"
                            disabled={isLoading}
                            {...passwordRegister}
                        />
                        {errors.password && (
                            <p className="text-sm text-destructive">{errors.password.message}</p>
                        )}
                        <PasswordStrength password={passwordValue} />
                    </div>
                    <div className="space-y-2">
                        <Label htmlFor="confirmPassword">Confirm Password</Label>
                        <PasswordInput
                            id="confirmPassword"
                            disabled={isLoading}
                            {...register('confirmPassword')}
                        />
                        {errors.confirmPassword && (
                            <p className="text-sm text-destructive">{errors.confirmPassword.message}</p>
                        )}
                    </div>
                </CardContent>
                <CardFooter className="flex flex-col gap-4">
                    <Button className="w-full" type="submit" disabled={isLoading}>
                        {isLoading ? "Resetting..." : "Reset password"}
                    </Button>
                    <Link
                        href="/login"
                        className="flex items-center justify-center gap-1 text-sm text-muted-foreground hover:text-primary transition-colors"
                    >
                        <ArrowLeft className="h-3 w-3" />
                        Back to sign in
                    </Link>
                </CardFooter>
            </form>
        </Card>
    )
}

export default function ResetPasswordPage() {
    return (
        <Suspense>
            <ResetPasswordForm />
        </Suspense>
    )
}
