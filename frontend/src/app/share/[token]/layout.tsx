import type { Metadata } from 'next'

/**
 * Layout for public workflow share pages.
 * Provides dynamic SEO metadata by fetching share data server-side,
 * plus minimal branded chrome (header + footer, no auth).
 */

interface ShareLayoutProps {
    children: React.ReactNode
    params: Promise<{ token: string }>
}

export async function generateMetadata({ params }: ShareLayoutProps): Promise<Metadata> {
    const { token } = await params

    try {
        const res = await fetch(
            `${process.env.NEXT_PUBLIC_BACKEND_URL}/api/v1/workflows/shared/${token}`,
            { next: { revalidate: 3600 } }
        )

        if (!res.ok) {
            return fallbackMetadata(token)
        }

        const data = await res.json()

        const title = data.workflow_name
            ? data.workflow_name.replace(/_/g, ' ')
            : 'Shared Result'

        const description = data.input_query
            ? data.input_query.length > 155
                ? data.input_query.slice(0, 152) + '...'
                : data.input_query
            : `View this shared workflow result on Leepi.ai`

        const pageUrl = `https://leepi.ai/share/${token}`

        return {
            title: `${title} | Leepi.ai`,
            description,
            openGraph: {
                title: `${title} | Leepi.ai`,
                description,
                type: 'article',
                url: pageUrl,
                siteName: 'Leepi.ai',
            },
            twitter: {
                card: 'summary_large_image',
                title: `${title} | Leepi.ai`,
                description,
            },
            alternates: {
                canonical: pageUrl,
            },
        }
    } catch {
        return fallbackMetadata(token)
    }
}

function fallbackMetadata(token: string): Metadata {
    return {
        title: 'Shared Result | Leepi.ai',
        description: 'View this shared workflow result on Leepi.ai — AI for all your knowledge sources.',
        openGraph: {
            title: 'Shared Result | Leepi.ai',
            description: 'View this shared workflow result on Leepi.ai — AI for all your knowledge sources.',
            type: 'article',
            url: `https://leepi.ai/share/${token}`,
            siteName: 'Leepi.ai',
        },
        alternates: {
            canonical: `https://leepi.ai/share/${token}`,
        },
    }
}

export default function ShareLayout({ children }: { children: React.ReactNode }) {
    return (
        <div className="min-h-screen bg-background">
            {/* Header */}
            <header className="border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
                <div className="max-w-4xl mx-auto px-4 py-3 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                        <div className="w-6 h-6 rounded-md bg-primary flex items-center justify-center">
                            <span className="text-xs font-bold text-primary-foreground">L</span>
                        </div>
                        <span className="text-sm font-semibold text-foreground">Leepi.ai</span>
                    </div>
                    <a
                        href="/register?utm_source=share&utm_medium=header"
                        className="bg-primary text-primary-foreground px-4 py-1.5 rounded-lg text-xs font-medium
                            hover:bg-primary/90 transition-colors"
                    >
                        Create your own — free
                    </a>
                </div>
            </header>

            {/* Content */}
            <main className="max-w-4xl mx-auto px-4 py-8">
                {children}
            </main>

            {/* Footer — viral CTA (Gamma/Loom pattern) */}
            <footer className="border-t border-border mt-auto bg-primary/5">
                <div className="max-w-4xl mx-auto px-4 py-6 text-center space-y-3">
                    <p className="text-sm font-medium text-foreground">
                        Build AI nano-apps like this in minutes
                    </p>
                    <a
                        href="/register?utm_source=share&utm_medium=footer"
                        className="inline-flex items-center gap-2 bg-primary text-primary-foreground
                            px-6 py-2.5 rounded-xl text-sm font-medium hover:bg-primary/90 transition-colors"
                    >
                        Create your own — free
                        <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                        </svg>
                    </a>
                    <p className="text-xs text-muted-foreground">
                        Powered by{' '}
                        <a href="https://leepi.ai" className="text-primary hover:underline" target="_blank" rel="noopener noreferrer">
                            Leepi.ai
                        </a>
                    </p>
                </div>
            </footer>
        </div>
    )
}
