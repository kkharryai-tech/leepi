"use client"

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import { useForm } from 'react-hook-form'
import { zodResolver } from '@hookform/resolvers/zod'
import * as z from 'zod'
import api from '@/lib/api'
import { getErrorMessage } from '@/lib/error-utils'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from '@/components/ui/card'
import { PasswordInput } from '@/components/ui/password-input'
import { PasswordStrength } from '@/components/ui/password-strength'
import { useConfetti } from '@/components/ui/confetti-burst'
import { trackEvent } from '@/lib/analytics'
import { toast } from 'sonner'
import { Check } from 'lucide-react'

const registerSchema = z.object({
    full_name: z.string().min(1, { message: "Full name is required" }),
    email: z.string().email({ message: "Invalid email address" }),
    password: z.string()
        .min(8, { message: "Password must be at least 8 characters" })
        .regex(/[a-z]/, { message: "Password must contain at least one lowercase letter" })
        .regex(/[A-Z]/, { message: "Password must contain at least one uppercase letter" })
        .regex(/\d/, { message: "Password must contain at least one digit" })
        .regex(/[@$!%*?&]/, { message: "Password must contain at least one special character (@$!%*?&)" }),
})

type RegisterFormValues = z.infer<typeof registerSchema>

export default function RegisterPage() {
    const router = useRouter()
    const [isLoading, setIsLoading] = useState(false)
    const [passwordValue, setPasswordValue] = useState('')
    const { fire: fireConfetti, ConfettiComponent } = useConfetti()

    const {
        register,
        handleSubmit,
        formState: { errors },
    } = useForm<RegisterFormValues>({
        resolver: zodResolver(registerSchema),
    })

    const onSubmit = async (data: RegisterFormValues) => {
        setIsLoading(true)
        try {
            await api.post('/auth/register', data)
            fireConfetti()
            trackEvent('signup_completed', { method: 'email' })
            toast.success('Account created successfully! Please log in.')
            // Delay redirect slightly so confetti is visible
            setTimeout(() => router.push('/login?registered=true'), 800)
        } catch (error: any) {
            toast.error(getErrorMessage(error, 'Something went wrong'))
            setIsLoading(false)
        }
    }

    const anyLoading = isLoading

    // Track password input for strength meter
    const passwordRegister = register('password', {
        onChange: (e) => setPasswordValue(e.target.value),
    })

    return (
        <div className="relative w-full">
            <ConfettiComponent />
            <Card className="w-full border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
                <CardHeader>
                    <CardTitle>Create an account</CardTitle>
                    <CardDescription>
                        Enter your details to create your account
                    </CardDescription>
                    <div className="flex flex-wrap gap-x-4 gap-y-1 pt-2">
                        {['Free forever tier', 'No credit card', '200 entity types'].map((text) => (
                            <span key={text} className="flex items-center gap-1 text-xs text-muted-foreground">
                                <Check className="w-3 h-3 text-primary" />
                                {text}
                            </span>
                        ))}
                    </div>
                </CardHeader>
                <form onSubmit={handleSubmit(onSubmit)}>
                    <CardContent className="space-y-4">
                        <div className="space-y-2">
                            <Label htmlFor="full_name">Full Name</Label>
                            <Input
                                id="full_name"
                                placeholder="John Doe"
                                disabled={anyLoading}
                                {...register('full_name')}
                            />
                            {errors.full_name && (
                                <p className="text-sm text-destructive">{errors.full_name.message}</p>
                            )}
                        </div>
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
                            <Label htmlFor="password">Password</Label>
                            <PasswordInput
                                id="password"
                                disabled={anyLoading}
                                {...passwordRegister}
                            />
                            {errors.password && (
                                <p className="text-sm text-destructive">{errors.password.message}</p>
                            )}
                            <PasswordStrength password={passwordValue} />
                        </div>
                    </CardContent>
                    <CardFooter className="flex flex-col space-y-4">
                        <Button className="w-full min-h-[48px]" type="submit" disabled={anyLoading}>
                            {isLoading ? "Creating account..." : "Create account"}
                        </Button>
                        <div className="text-sm text-center text-muted-foreground">
                            Already have an account?{" "}
                            <Link href="/login" className="text-primary hover:underline">
                                Sign in
                            </Link>
                        </div>
                    </CardFooter>
                </form>
            </Card>
        </div>
    )
}
