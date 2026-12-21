import Link from 'next/link'
import { Check } from 'lucide-react'
import { JsonLd } from '@/components/seo/json-ld'
import { FadeIn, StaggerContainer, StaggerItem } from '@/components/marketing/fade-in'
import { PageHero } from '@/components/marketing/page-hero'
import { Section } from '@/components/marketing/section'
import { CtaSection } from '@/components/marketing/cta-section'
import { MK } from '@/components/marketing/styles'

interface Feature {
    slug: string
    name: string
    tagline: string
    description: string
    highlights: string[]
}

interface FAQ {
    question: string
    answer: string
}

interface FeatureDetailLayoutProps {
    feature: Feature
    faqs: FAQ[]
}

export function FeatureDetailLayout({ feature, faqs }: FeatureDetailLayoutProps) {
    const breadcrumbSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'BreadcrumbList' as const,
        itemListElement: [
            { '@type': 'ListItem' as const, position: 1, name: 'Home', item: 'https://leepi.ai' },
            { '@type': 'ListItem' as const, position: 2, name: 'Features', item: 'https://leepi.ai/features' },
            { '@type': 'ListItem' as const, position: 3, name: feature.name, item: `https://leepi.ai/features/${feature.slug}` },
        ],
    }

    const faqSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'FAQPage' as const,
        mainEntity: faqs.map(faq => ({
            '@type': 'Question' as const,
            name: faq.question,
            acceptedAnswer: { '@type': 'Answer' as const, text: faq.answer },
        })),
    }

    return (
        <>
            <JsonLd data={[breadcrumbSchema, faqSchema]} />

            <PageHero
                title={feature.name}
                subtitle={feature.description}
                breadcrumb={[{ label: 'Features', href: '/features' }]}
            />

            {/* Highlights */}
            <Section title="Key capabilities">
                <StaggerContainer className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    {feature.highlights.map((highlight) => (
                        <StaggerItem key={highlight}>
                            <div className="flex items-start gap-3 rounded-xl glass-card p-4">
                                <Check className="w-4 h-4 text-primary mt-0.5 shrink-0" />
                                <span className="text-sm text-white/45">{highlight}</span>
                            </div>
                        </StaggerItem>
                    ))}
                </StaggerContainer>
            </Section>

            {/* FAQ */}
            <Section title="Frequently asked questions" narrow>
                <StaggerContainer className="space-y-8">
                    {faqs.map((faq) => (
                        <StaggerItem key={faq.question}>
                            <h3 className="text-base font-semibold text-foreground mb-2">{faq.question}</h3>
                            <p className="text-sm text-white/40 leading-relaxed">{faq.answer}</p>
                        </StaggerItem>
                    ))}
                </StaggerContainer>
            </Section>

            <CtaSection
                title="Try it yourself"
                description="Upload a document and see this feature in action. No credit card required."
            />
        </>
    )
}
