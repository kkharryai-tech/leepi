import { Check } from 'lucide-react'
import { JsonLd } from '@/components/seo/json-ld'
import { FadeIn, StaggerContainer, StaggerItem } from '@/components/marketing/fade-in'
import { PageHero } from '@/components/marketing/page-hero'
import { Section } from '@/components/marketing/section'
import { CtaSection } from '@/components/marketing/cta-section'
import { MK } from '@/components/marketing/styles'

interface Capability {
    title: string
    detail: string
}

interface UseCase {
    slug: string
    name: string
    tagline: string
    description: string
    capabilities: Capability[]
    relevantTemplates: string[]
}

interface FAQ {
    question: string
    answer: string
}

interface UseCaseDetailLayoutProps {
    useCase: UseCase
    faqs: FAQ[]
}

export function UseCaseDetailLayout({ useCase, faqs }: UseCaseDetailLayoutProps) {
    const breadcrumbSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'BreadcrumbList' as const,
        itemListElement: [
            { '@type': 'ListItem' as const, position: 1, name: 'Home', item: 'https://leepi.ai' },
            { '@type': 'ListItem' as const, position: 2, name: 'Use Cases', item: 'https://leepi.ai/use-cases' },
            { '@type': 'ListItem' as const, position: 3, name: useCase.name, item: `https://leepi.ai/use-cases/${useCase.slug}` },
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
                title={useCase.name}
                subtitle={useCase.description}
                breadcrumb={[{ label: 'Use Cases', href: '/use-cases' }]}
            />

            {/* Capabilities */}
            <Section title="What you can do">
                <StaggerContainer className="grid grid-cols-1 sm:grid-cols-2 gap-6">
                    {useCase.capabilities.map((cap) => (
                        <StaggerItem key={cap.title}>
                            <div className="rounded-2xl glass-card glass-card-glow p-5">
                                <h3 className="text-base font-semibold text-foreground mb-2">{cap.title}</h3>
                                <p className="text-sm text-white/40 leading-relaxed">{cap.detail}</p>
                            </div>
                        </StaggerItem>
                    ))}
                </StaggerContainer>
            </Section>

            {/* Relevant Templates */}
            <Section title="Relevant templates">
                <StaggerContainer className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {useCase.relevantTemplates.map((template) => (
                        <StaggerItem key={template}>
                            <div className="flex items-center gap-3 rounded-xl glass-card p-4">
                                <Check className="w-4 h-4 text-primary shrink-0" />
                                <span className="text-sm text-white/45">{template}</span>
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
                title={`Start using Leepi.ai for ${useCase.name.toLowerCase()}`}
                description="Upload your documents and start asking questions. No credit card required."
            />
        </>
    )
}
