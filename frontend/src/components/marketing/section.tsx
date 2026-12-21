import { cn } from '@/lib/utils'
import { FadeIn } from '@/components/marketing/fade-in'
import { MK } from '@/components/marketing/styles'

interface SectionProps {
    children: React.ReactNode
    className?: string
    /** Optional section title */
    title?: string
    /** Optional section description */
    description?: string
    /** Use narrow container (max-w-3xl) for long text */
    narrow?: boolean
}

export function Section({ children, className, title, description, narrow }: SectionProps) {
    return (
        <section className={cn(MK.section, className)}>
            <div className={cn(MK.container, narrow && 'max-w-3xl')}>
                {title && (
                    <FadeIn>
                        <h2 className={cn(MK.h2, 'text-foreground text-center mb-4')}>
                            {title}
                        </h2>
                    </FadeIn>
                )}
                {description && (
                    <FadeIn delay={0.1}>
                        <p className="text-white/45 text-center mb-12 text-sm sm:text-base max-w-2xl mx-auto">
                            {description}
                        </p>
                    </FadeIn>
                )}
                {!title && !description ? children : <div>{children}</div>}
            </div>
        </section>
    )
}
