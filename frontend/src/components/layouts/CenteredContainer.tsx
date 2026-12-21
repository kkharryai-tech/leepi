/**
 * Centered Container Component
 *
 * Max-width wrapper for centered single-column layout (Perplexity style)
 */

import { ReactNode } from 'react'

interface CenteredContainerProps {
    children: ReactNode
    maxWidth?: 'sm' | 'md' | 'lg' | 'xl' | '2xl' | '3xl'
    className?: string
}

export function CenteredContainer({
    children,
    maxWidth = '3xl',
    className = '',
}: CenteredContainerProps) {
    const maxWidthClasses = {
        sm: 'max-w-sm',
        md: 'max-w-md',
        lg: 'max-w-lg',
        xl: 'max-w-xl',
        '2xl': 'max-w-2xl',
        '3xl': 'max-w-3xl',
    }

    return (
        <div className={`${maxWidthClasses[maxWidth]} mx-auto px-6 py-8 ${className}`}>
            {children}
        </div>
    )
}
