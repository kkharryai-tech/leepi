import type { Metadata } from 'next'
import Link from 'next/link'
import { USE_CASES } from '@/data/use-cases'
import { JsonLd } from '@/components/seo/json-ld'
import { ArrowRight, Stethoscope, Scale, TrendingUp, GraduationCap, Microscope } from 'lucide-react'
import { StaggerContainer, StaggerItem } from '@/components/marketing/fade-in'
import { PageHero } from '@/components/marketing/page-hero'
import { CtaSection } from '@/components/marketing/cta-section'
import { MK } from '@/components/marketing/styles'

const USE_CASE_ICON_MAP = {
    stethoscope: Stethoscope,
    scale: Scale,
    'trending-up': TrendingUp,
    'graduation-cap': GraduationCap,
    microscope: Microscope,
} as const

export const metadata: Metadata = {
    title: 'Use Cases',
    description:
        'Discover how Leepi.ai serves healthcare, legal, finance, education, and research teams with multimodal RAG, domain-specific NER, and AI-powered document workflows.',
    alternates: { canonical: '/use-cases' },
}

export default function UseCasesPage() {
    const breadcrumbSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'BreadcrumbList' as const,
        itemListElement: [
            { '@type': 'ListItem' as const, position: 1, name: 'Home', item: 'https://leepi.ai' },
            { '@type': 'ListItem' as const, position: 2, name: 'Use Cases', item: 'https://leepi.ai/use-cases' },
        ],
    }

    return (
        <>
            <JsonLd data={breadcrumbSchema} />

            <PageHero
                title="Use Cases"
                subtitle="AI that adapts to your industry and workflow."
            />

            <div className={MK.container}>
                <StaggerContainer className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                    {USE_CASES.map(uc => {
                        const Icon = USE_CASE_ICON_MAP[uc.icon]
                        return (
                            <StaggerItem key={uc.slug}>
                                <Link
                                    href={`/use-cases/${uc.slug}`}
                                    className="group block rounded-2xl glass-card glass-card-glow p-4 sm:p-6 h-full"
                                >
                                    <div className="flex items-start gap-3 mb-2">
                                        <div className="w-9 h-9 rounded-lg bg-primary/10 flex items-center justify-center shrink-0 transition-transform duration-300 group-hover:scale-110">
                                            <Icon className="w-4.5 h-4.5 text-primary" />
                                        </div>
                                        <h2 className={`${MK.h3} text-foreground group-hover:text-primary transition-colors`}>
                                            {uc.name}
                                        </h2>
                                    </div>
                                    <p className="text-sm text-white/40 mb-3">{uc.tagline}</p>
                                    <p className="text-sm text-white/30 leading-relaxed line-clamp-3">{uc.description}</p>
                                    <span className="inline-flex items-center gap-1 mt-4 text-sm font-medium text-primary/80">
                                        Learn more
                                        <ArrowRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                                    </span>
                                </Link>
                            </StaggerItem>
                        )
                    })}
                </StaggerContainer>
            </div>

            <CtaSection
                title="Works with any document type"
                description="These are just the most common use cases. Upload anything and start asking questions."
            />
        </>
    )
}
