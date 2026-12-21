'use client'

import { useMemo } from 'react'
import { Check, X } from 'lucide-react'
import { cn } from '@/lib/utils'

interface PasswordStrengthProps {
    password: string
}

interface Requirement {
    label: string
    met: boolean
}

/**
 * Password strength meter with requirement checklist.
 *
 * Shows 4 colored bars (red/orange/yellow/green) and a checklist
 * of 5 requirements matching the backend Pydantic validation rules.
 */
export function PasswordStrength({ password }: PasswordStrengthProps) {
    const requirements: Requirement[] = useMemo(() => [
        { label: 'At least 8 characters', met: password.length >= 8 },
        { label: 'One lowercase letter', met: /[a-z]/.test(password) },
        { label: 'One uppercase letter', met: /[A-Z]/.test(password) },
        { label: 'One digit', met: /\d/.test(password) },
        { label: 'One special character (@$!%*?&)', met: /[@$!%*?&]/.test(password) },
    ], [password])

    const score = requirements.filter((r) => r.met).length

    const strengthLabel = score <= 1 ? 'Weak' : score <= 2 ? 'Fair' : score <= 3 ? 'Good' : score <= 4 ? 'Strong' : 'Very strong'
    const strengthColor = score <= 1 ? 'text-red-500' : score <= 2 ? 'text-orange-500' : score <= 3 ? 'text-yellow-500' : 'text-green-500'

    const barColors = [
        score >= 1 ? (score <= 1 ? 'bg-red-500' : score <= 2 ? 'bg-orange-500' : score <= 3 ? 'bg-yellow-500' : 'bg-green-500') : 'bg-muted',
        score >= 2 ? (score <= 2 ? 'bg-orange-500' : score <= 3 ? 'bg-yellow-500' : 'bg-green-500') : 'bg-muted',
        score >= 3 ? (score <= 3 ? 'bg-yellow-500' : 'bg-green-500') : 'bg-muted',
        score >= 4 ? 'bg-green-500' : 'bg-muted',
    ]

    if (!password) return null

    return (
        <div className="space-y-2">
            {/* Strength bars */}
            <div className="flex gap-1">
                {barColors.map((color, i) => (
                    <div
                        key={i}
                        className={cn('h-1 flex-1 rounded-full transition-colors duration-300', color)}
                    />
                ))}
            </div>
            <p className={cn('text-xs font-medium transition-colors', strengthColor)}>
                {strengthLabel}
            </p>

            {/* Requirement checklist */}
            <ul className="space-y-1">
                {requirements.map((req) => (
                    <li key={req.label} className="flex items-center gap-1.5 text-xs">
                        {req.met ? (
                            <Check className="h-3 w-3 text-green-500" />
                        ) : (
                            <X className="h-3 w-3 text-muted-foreground" />
                        )}
                        <span className={req.met ? 'text-muted-foreground' : 'text-muted-foreground/70'}>
                            {req.label}
                        </span>
                    </li>
                ))}
            </ul>
        </div>
    )
}
