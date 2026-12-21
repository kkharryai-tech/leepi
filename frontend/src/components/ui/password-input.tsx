'use client'

import * as React from 'react'
import { useState, forwardRef } from 'react'
import { Eye, EyeOff } from 'lucide-react'
import { cn } from '@/lib/utils'
import { Input, type InputProps } from '@/components/ui/input'

/**
 * Password input with visibility toggle (eye icon).
 *
 * Wraps the standard Input component. Click the eye icon to
 * toggle between masked and plain text.
 */
const PasswordInput = forwardRef<HTMLInputElement, Omit<InputProps, 'type'>>(
    ({ className, ...props }, ref) => {
        const [visible, setVisible] = useState(false)

        return (
            <div className="relative">
                <Input
                    ref={ref}
                    type={visible ? 'text' : 'password'}
                    className={cn('pr-10', className)}
                    {...props}
                />
                <button
                    type="button"
                    tabIndex={-1}
                    aria-label={visible ? 'Hide password' : 'Show password'}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground transition-colors"
                    onClick={() => setVisible((v) => !v)}
                >
                    {visible ? (
                        <EyeOff className="h-4 w-4" />
                    ) : (
                        <Eye className="h-4 w-4" />
                    )}
                </button>
            </div>
        )
    }
)
PasswordInput.displayName = 'PasswordInput'

export { PasswordInput }
