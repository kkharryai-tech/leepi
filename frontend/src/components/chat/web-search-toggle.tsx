'use client'

import { Globe } from 'lucide-react'
import { cn } from '@/lib/utils'

interface WebSearchToggleProps {
    enabled: boolean
    onToggle: () => void
    disabled?: boolean
    /** Hide toggle until user has documents (progressive disclosure) */
    hasDocuments?: boolean
    /** Called when user enables web search for the first time (for toast) */
    onFirstEnable?: () => void
}

export function WebSearchToggle({
    enabled,
    onToggle,
    disabled,
    hasDocuments,
    onFirstEnable,
}: WebSearchToggleProps) {
    // Progressive disclosure: hide until user has uploaded docs
    if (hasDocuments === false) return null

    const handleClick = () => {
        if (disabled) return
        // Fire first-enable callback when turning ON (not OFF)
        if (!enabled && onFirstEnable) {
            onFirstEnable()
        }
        onToggle()
    }

    return (
        <button
            type="button"
            role="switch"
            aria-checked={enabled}
            aria-label="Toggle web search"
            disabled={disabled}
            onClick={handleClick}
            className={cn(
                'flex items-center gap-1.5 rounded-full px-2.5 py-1.5 text-[11px] font-medium',
                'transition-all duration-200 shrink-0',
                'border',
                enabled
                    ? 'bg-primary/10 border-primary/30 text-primary'
                    : 'bg-secondary border-transparent text-muted-foreground hover:text-foreground',
                disabled && 'opacity-50 cursor-not-allowed',
            )}
        >
            <Globe className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden sm:inline">Web</span>
            <div
                className={cn(
                    'h-3 w-5 rounded-full transition-colors duration-200 relative',
                    enabled ? 'bg-primary' : 'bg-muted-foreground/30',
                )}
            >
                <div
                    className={cn(
                        'absolute top-0.5 h-2 w-2 rounded-full bg-white transition-transform duration-200',
                        enabled ? 'translate-x-2.5' : 'translate-x-0.5',
                    )}
                />
            </div>
        </button>
    )
}
