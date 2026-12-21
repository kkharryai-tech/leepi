import type { Metadata, Viewport } from 'next'
import { Inter, Patrick_Hand } from 'next/font/google'
import '@/styles/globals.css'
import { Providers } from './providers'
import { ErrorBoundary } from '@/components/error/ErrorBoundary'
import { SwRegister } from '@/components/pwa/sw-register'

const inter = Inter({
    subsets: ['latin'],
    weight: ['400', '500', '600', '700'],
    variable: '--font-inter',
    display: 'swap',
})

const patrickHand = Patrick_Hand({
    subsets: ['latin'],
    weight: '400',
    variable: '--font-display',
    display: 'swap',
})

export const viewport: Viewport = {
    width: 'device-width',
    initialScale: 1,
    viewportFit: 'cover',
    interactiveWidget: 'resizes-content',
}

export const metadata: Metadata = {
    metadataBase: new URL('https://leepi.ai'),
    appleWebApp: {
        capable: true,
        statusBarStyle: 'black-translucent',
        title: 'Leepi.ai',
    },
    other: {
        'mobile-web-app-capable': 'yes',
    },
    title: {
        default: 'Leepi.ai - Multimodal AI Platform',
        template: '%s | Leepi.ai',
    },
    description:
        'Upload documents, images, audio, and video — analyze and chat with your knowledge using advanced RAG technology.',
    keywords: [
        'multimodal AI',
        'RAG',
        'document analysis',
        'audio transcription',
        'video AI',
        'intelligent search',
    ],
    authors: [{ name: 'Leepi.ai' }],
    creator: 'Leepi.ai',
    openGraph: {
        type: 'website',
        locale: 'en_US',
        siteName: 'Leepi.ai',
        title: 'Leepi.ai - Multimodal AI Platform',
        description:
            'Upload documents, images, audio, and video — analyze and chat with your knowledge using advanced RAG technology.',
        images: [
            { url: '/opengraph-image', width: 1200, height: 630, alt: 'Leepi.ai - Multimodal AI Platform' },
        ],
    },
    twitter: {
        card: 'summary_large_image',
        title: 'Leepi.ai - Multimodal AI Platform',
        description: 'AI-powered multimodal intelligence for teams.',
        images: ['/opengraph-image'],
    },
    robots: { index: true, follow: true },
    alternates: { canonical: '/' },
    icons: {
        apple: '/apple-touch-icon.png',
    },
}

export default function RootLayout({
    children,
}: {
    children: React.ReactNode
}) {
    return (
        <html lang="en" suppressHydrationWarning>
            <head>
                {/* Inline theme script — runs before first paint to prevent light→dark flash.
                    Default to dark (matches ThemeProvider defaultTheme="dark").
                    Only go light if user explicitly chose 'light' or chose 'system' with light OS pref. */}
                <script
                    dangerouslySetInnerHTML={{
                        __html: `(function(){try{var t=localStorage.getItem('leepi-ui-theme');if(t==='light'||(t==='system'&&!matchMedia('(prefers-color-scheme:dark)').matches)){}else{document.documentElement.classList.add('dark')}}catch(e){}})()`,
                    }}
                />
                {/* GA4 — only loaded when NEXT_PUBLIC_GA4_ID is set */}
                {process.env.NEXT_PUBLIC_GA4_ID && (
                    <>
                        <script
                            async
                            src={`https://www.googletagmanager.com/gtag/js?id=${process.env.NEXT_PUBLIC_GA4_ID}`}
                        />
                        <script
                            dangerouslySetInnerHTML={{
                                __html: `window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments)}gtag('js',new Date());gtag('config','${process.env.NEXT_PUBLIC_GA4_ID}')`,
                            }}
                        />
                    </>
                )}
            </head>
            <body className={`${inter.variable} ${patrickHand.variable} font-sans`}>
                <ErrorBoundary>
                    <Providers>{children}</Providers>
                </ErrorBoundary>
                <SwRegister />
                <script
                    type="application/ld+json"
                    dangerouslySetInnerHTML={{
                        __html: JSON.stringify([
                            {
                                '@context': 'https://schema.org',
                                '@type': 'Organization',
                                name: 'Leepi.ai',
                                url: 'https://leepi.ai',
                                logo: 'https://leepi.ai/icon-512.png',
                                description: 'AI-powered multimodal intelligence platform for documents, audio, video, and images',
                            },
                            {
                                '@context': 'https://schema.org',
                                '@type': 'SoftwareApplication',
                                name: 'Leepi.ai',
                                applicationCategory: 'BusinessApplication',
                                operatingSystem: 'Web',
                                url: 'https://leepi.ai',
                                offers: [
                                    { '@type': 'Offer', name: 'Free', price: '0', priceCurrency: 'USD' },
                                    { '@type': 'Offer', name: 'Starter', price: '15', priceCurrency: 'USD' },
                                    { '@type': 'Offer', name: 'Pro', price: '49', priceCurrency: 'USD' },
                                    { '@type': 'Offer', name: 'Business', price: '199', priceCurrency: 'USD' },
                                ],
                                featureList: [
                                    'Multimodal RAG (PDF, DOCX, images, audio, video)',
                                    'AI chat with citation tracking',
                                    'Knowledge graph with 200 entity types',
                                    'ColPali visual document search',
                                    'NL-to-workflow Studio with 15 output types',
                                    'Google Drive, Notion, Slack connectors',
                                ],
                            },
                        ]).replace(/</g, '\\u003c'),
                    }}
                />
            </body>
        </html>
    )
}
