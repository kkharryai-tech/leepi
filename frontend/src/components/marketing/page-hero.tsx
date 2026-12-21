import Link from 'next/link'
import { ArrowRight } from 'lucide-react'
import { FadeIn } from '@/components/marketing/fade-in'
import { MK } from '@/components/marketing/styles'

interface PageHeroProps {
    title: string
    subtitle?: string
    /** Apply gradient text effect to title */
    gradient?: boolean
    /** Show CTA button */
    cta?: { label: string; href: string }
    /** Show secondary ghost CTA */
    secondaryCta?: { label: string; href: string }
    /** Optional breadcrumb */
    breadcrumb?: { label: string; href: string }[]
}

export function PageHero({ title, subtitle, gradient, cta, secondaryCta, breadcrumb }: PageHeroProps) {
    return (
        <section className="relative pt-14 sm:pt-20 lg:pt-28 pb-8 sm:pb-12 text-center">
            {gradient && <div className="absolute inset-0 glow-hero pointer-events-none" />}
            <div className={`${MK.container} relative max-w-3xl`}>
                {breadcrumb && (
                    <FadeIn>
                        <nav className="text-sm text-white/30 mb-8">
                            <Link href="/" className="hover:text-white/60 transition-colors">Home</Link>
                            {breadcrumb.map((crumb) => (
                                <span key={crumb.href}>
                                    <span className="mx-2">/</span>
                                    <Link href={crumb.href} className="hover:text-white/60 transition-colors">
                                        {crumb.label}
                                    </Link>
                                </span>
                            ))}
                        </nav>
                    </FadeIn>
                )}
                <FadeIn>
                    <h1 className={`${MK.h1} ${gradient ? 'text-gradient-hero' : 'text-foreground'}`}>
                        {title}
                    </h1>
                </FadeIn>
                {subtitle && (
                    <FadeIn delay={0.1}>
                        <p className="mt-4 text-base sm:text-lg text-white/45 max-w-xl mx-auto leading-relaxed">
                            {subtitle}
                        </p>
                    </FadeIn>
                )}
                {(cta || secondaryCta) && (
                    <FadeIn delay={0.2}>
                        <div className="mt-8 flex flex-wrap items-center justify-center gap-4">
                            {cta && (
                                <Link
                                    href={cta.href}
                                    className="btn-gradient inline-flex min-h-[44px] items-center gap-2 px-7 py-3 rounded-xl text-sm font-medium"
                                >
                                    {cta.label}
                                    <ArrowRight className="w-4 h-4" />
                                </Link>
                            )}
                            {secondaryCta && (
                                <Link
                                    href={secondaryCta.href}
                                    className="inline-flex min-h-[44px] items-center gap-2 px-7 py-3 rounded-xl text-sm font-medium text-white/60 border border-white/10 hover:border-white/20 hover:text-white/80 transition-all"
                                >
                                    {secondaryCta.label}
                                </Link>
                            )}
                        </div>
                    </FadeIn>
                )}
            </div>
        </section>
    )
}
