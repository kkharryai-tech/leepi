import { cn } from '@/lib/utils'

interface LeepiLogoProps {
    size?: 'sm' | 'md' | 'lg'
    variant?: 'nav' | 'hero'
    className?: string
}

/**
 * Leepi wordmark logo.
 *
 * - nav (default): "leepi" in foreground with orange ".ai"
 * - hero: "leepi" in orange with ".ai" superscript above-right
 */
export function LeepiLogo({ size = 'md', variant = 'nav', className }: LeepiLogoProps) {
    const sizeMap = {
        sm: 'text-lg',
        md: 'text-xl',
        lg: 'text-5xl',
    }

    if (variant === 'hero') {
        return (
            <span
                data-testid="leepi-logo"
                className={cn(
                    'font-display tracking-tight inline-flex items-start',
                    sizeMap[size],
                    className
                )}
            >
                <span className="text-primary">leepi</span>
                <span className="text-foreground/70" style={{ fontSize: '0.35em', lineHeight: 1, marginTop: '0.1em' }}>.ai</span>
            </span>
        )
    }

    return (
        <span
            data-testid="leepi-logo"
            className={cn(
                'font-display tracking-tight text-foreground',
                sizeMap[size],
                className
            )}
        >
            leepi<span className="text-primary">.ai</span>
        </span>
    )
}
