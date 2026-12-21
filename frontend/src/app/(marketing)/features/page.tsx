import type { Metadata } from 'next'
import Link from 'next/link'
import { FEATURES } from '@/data/features'
import { JsonLd } from '@/components/seo/json-ld'
import { StaggerContainer, StaggerItem } from '@/components/marketing/fade-in'
import { PageHero } from '@/components/marketing/page-hero'
import { CtaSection } from '@/components/marketing/cta-section'
import { MK } from '@/components/marketing/styles'

export const metadata: Metadata = {
    title: 'Features',
    description:
        'Leepi.ai features: RAG pipeline with cited answers, multimodal document processing, Studio AI workflows, knowledge graph, visual document search, and third-party connectors.',
    alternates: { canonical: '/features' },
}

const ICON_MAP: Record<string, string> = {
    search: 'M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z',
    layers: 'M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5',
    sparkles:
        'M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z',
    network:
        'M4 6a2 2 0 114 0 2 2 0 01-4 0zm12 0a2 2 0 114 0 2 2 0 01-4 0zM10 18a2 2 0 114 0 2 2 0 01-4 0zM6 6h12M6 6l6 12M18 6l-6 12',
    eye: 'M15 12a3 3 0 11-6 0 3 3 0 016 0zM2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z',
    plug: 'M13 10V3L4 14h7v7l9-11h-7z',
}

export default function FeaturesPage() {
    const breadcrumbSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'BreadcrumbList' as const,
        itemListElement: [
            { '@type': 'ListItem' as const, position: 1, name: 'Home', item: 'https://leepi.ai' },
            { '@type': 'ListItem' as const, position: 2, name: 'Features', item: 'https://leepi.ai/features' },
        ],
    }

    const faqSchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'FAQPage' as const,
        mainEntity: [
            {
                '@type': 'Question' as const,
                name: 'What file types does Leepi.ai support?',
                acceptedAnswer: {
                    '@type': 'Answer' as const,
                    text: 'Leepi.ai supports PDFs (including scanned/OCR), Word documents (DOCX), Excel spreadsheets (XLSX), PowerPoint presentations (PPTX), images (PNG, JPEG, GIF, WEBP), audio files (MP3, WAV, M4A, OGG, FLAC), and video files.',
                },
            },
            {
                '@type': 'Question' as const,
                name: 'How does the RAG pipeline produce cited answers?',
                acceptedAnswer: {
                    '@type': 'Answer' as const,
                    text: 'Every answer includes inline citations linking back to the exact source documents and passages. The pipeline combines multiple search methods and intelligent reranking to find the most relevant content.',
                },
            },
            {
                '@type': 'Question' as const,
                name: 'Is Leepi.ai free to use?',
                acceptedAnswer: {
                    '@type': 'Answer' as const,
                    text: 'Yes. The free tier includes 10 documents, 100 MB storage, 15 queries per day, and access to the full RAG pipeline, chat, and Studio workflows. No credit card required.',
                },
            },
        ],
    }

    return (
        <>
            <JsonLd data={[breadcrumbSchema, faqSchema]} />

            <PageHero
                title="Features"
                subtitle="Everything you need to turn documents into actionable knowledge."
            />

            <div className={MK.container}>
                <StaggerContainer className="grid grid-cols-1 sm:grid-cols-2 gap-4 sm:gap-6 mb-16">
                    {FEATURES.map((feature) => (
                        <StaggerItem key={feature.slug}>
                            <Link
                                href={`/features/${feature.slug}`}
                                className="group block rounded-2xl glass-card glass-card-glow p-4 sm:p-6 h-full"
                            >
                                <div className="flex items-start gap-4 mb-3">
                                    <div className="w-10 h-10 rounded-xl bg-primary/10 flex items-center justify-center shrink-0 transition-transform duration-300 group-hover:scale-110">
                                        <svg
                                            xmlns="http://www.w3.org/2000/svg"
                                            className="w-5 h-5 text-primary"
                                            fill="none"
                                            viewBox="0 0 24 24"
                                            stroke="currentColor"
                                            strokeWidth={1.5}
                                        >
                                            <path strokeLinecap="round" strokeLinejoin="round" d={ICON_MAP[feature.icon]} />
                                        </svg>
                                    </div>
                                    <div>
                                        <h2 className={`${MK.h3} text-foreground group-hover:text-primary transition-colors flex items-center gap-2`}>
                                            {feature.name}
                                            {feature.isNew && (
                                                <span className="text-xs font-medium bg-primary/10 text-primary px-2 py-0.5 rounded-full">
                                                    New
                                                </span>
                                            )}
                                        </h2>
                                        <p className="text-sm text-white/40 mt-1">{feature.tagline}</p>
                                    </div>
                                </div>
                                <ul className="space-y-1.5 text-sm text-white/40 ml-10 sm:ml-14">
                                    {feature.highlights.slice(0, 3).map((h) => (
                                        <li key={h} className="flex items-start gap-2">
                                            <span className="text-primary/40 mt-1.5 shrink-0">&#8226;</span>
                                            <span>{h}</span>
                                        </li>
                                    ))}
                                </ul>
                            </Link>
                        </StaggerItem>
                    ))}
                </StaggerContainer>
            </div>

            <CtaSection
                title="Ready to get started?"
                description="No credit card required. Upload your first document and see for yourself."
                buttonLabel="Get started free"
            />
        </>
    )
}
