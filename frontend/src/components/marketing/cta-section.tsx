import Link from 'next/link'
import { ArrowRight } from 'lucide-react'
import { FadeIn } from '@/components/marketing/fade-in'
import { MK } from '@/components/marketing/styles'

interface CtaSectionProps {
    title: string
    description: string
    buttonLabel?: string
    buttonHref?: string
}

export function CtaSection({
    title,
    description,
    buttonLabel = 'Start Free',
    buttonHref = '/register',
}: CtaSectionProps) {
    return (
        <FadeIn className={MK.section}>
            <div className={MK.container}>
                <div className="relative text-center rounded-2xl glass-card p-6 sm:p-10 lg:p-14 overflow-hidden">
                    <div className="absolute inset-0 glow-hero pointer-events-none opacity-50" />
                    <div className="relative">
                        <h2 className={`${MK.h2} text-foreground mb-3`}>
                            {title}
                        </h2>
                        <p className="text-white/45 mb-8 text-sm sm:text-base max-w-lg mx-auto">
                            {description}
                        </p>
                        <Link
                            href={buttonHref}
                            className="btn-gradient inline-flex min-h-[44px] items-center gap-2 px-7 py-3 rounded-xl text-sm font-medium"
                        >
                            {buttonLabel}
                            <ArrowRight className="w-4 h-4" />
                        </Link>
                    </div>
                </div>
            </div>
        </FadeIn>
    )
}
