import type { Metadata } from 'next'
import { PageHero } from '@/components/marketing/page-hero'
import { CtaSection } from '@/components/marketing/cta-section'
import { JsonLd } from '@/components/seo/json-ld'
import { MK } from '@/components/marketing/styles'
import { GalleryGrid } from '@/components/gallery/gallery-grid'

export const metadata: Metadata = {
    title: 'Nano-App Gallery',
    description: 'Browse AI-powered nano-apps created with Leepi.ai. Flashcards, summaries, analysis tools, Kanban boards, and more — all generated from your documents.',
    alternates: { canonical: '/gallery' },
    openGraph: {
        title: 'Nano-App Gallery | Leepi.ai',
        description: 'Explore AI nano-apps created by the community. Find study tools, research aids, and business templates.',
        url: 'https://leepi.ai/gallery',
        siteName: 'Leepi.ai',
    },
}

export default function GalleryPage() {
    const gallerySchema = {
        '@context': 'https://schema.org' as const,
        '@type': 'CollectionPage' as const,
        name: 'Nano-App Gallery',
        description: 'Browse AI-powered nano-apps created with Leepi.ai',
        url: 'https://leepi.ai/gallery',
        provider: {
            '@type': 'Organization' as const,
            name: 'Leepi.ai',
            url: 'https://leepi.ai',
        },
    }

    return (
        <>
            <JsonLd data={gallerySchema} />

            <PageHero
                title="Nano-App Gallery"
                subtitle="Explore AI-powered nano-apps created by the community"
            />

            <div className={MK.container}>
                <GalleryGrid />
            </div>

            <CtaSection
                title="Ready to create your own?"
                description="Build AI-powered nano-apps from your documents in minutes. No code required."
                buttonLabel="Create your own — free"
                buttonHref="/register?utm_source=gallery&utm_medium=cta"
            />
        </>
    )
}
