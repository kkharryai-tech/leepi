import type { Metadata } from 'next'

/**
 * Layout for public chat share pages.
 * Provides dynamic SEO metadata by fetching chat share data server-side,
 * plus minimal branded chrome (header + footer, no auth).
 */

interface ChatShareLayoutProps {
    children: React.ReactNode
    params: Promise<{ token: string }>
}

export async function generateMetadata({ params }: ChatShareLayoutProps): Promise<Metadata> {
    const { token } = await params

    try {
        const res = await fetch(
            `${process.env.NEXT_PUBLIC_BACKEND_URL}/api/v1/chat/shared/${token}`,
            { next: { revalidate: 3600 } }
        )

        if (!res.ok) {
            return fallbackMetadata(token)
        }

        const data = await res.json()

        const title = data.title || 'Shared Chat'

        // Build description from first assistant message or message count
        let description: string
        const firstAssistant = data.messages?.find(
            (m: { role: string; content: string }) => m.role === 'assistant' && m.content
        )
        if (firstAssistant) {
            const content = firstAssistant.content
            description = content.length > 155
                ? content.slice(0, 152) + '...'
                : content
        } else {
            const count = data.message_count || data.messages?.length || 0
            description = `A shared chat conversation on Leepi.ai with ${count} messages.`
        }

        const pageUrl = `https://leepi.ai/share/chat/${token}`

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
        title: 'Shared Chat | Leepi.ai',
        description: 'View this shared chat conversation on Leepi.ai — AI for all your knowledge sources.',
        openGraph: {
            title: 'Shared Chat | Leepi.ai',
            description: 'View this shared chat conversation on Leepi.ai — AI for all your knowledge sources.',
            type: 'article',
            url: `https://leepi.ai/share/chat/${token}`,
            siteName: 'Leepi.ai',
        },
        alternates: {
            canonical: `https://leepi.ai/share/chat/${token}`,
        },
    }
}

export default function SharedChatLayout({ children }: { children: React.ReactNode }) {
    return (
        <div className="min-h-screen bg-background flex flex-col">
            {/* Header */}
            <header className="border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
                <div className="max-w-3xl mx-auto px-4 py-3 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                        <div className="w-6 h-6 rounded-md bg-primary flex items-center justify-center">
                            <span className="text-xs font-bold text-primary-foreground">L</span>
                        </div>
                        <span className="text-sm font-semibold text-foreground">Leepi.ai</span>
                    </div>
                    <span className="text-xs text-muted-foreground">Shared Chat</span>
                </div>
            </header>

            {/* Content */}
            <main className="flex-1 max-w-3xl mx-auto w-full px-4 py-8">
                {children}
            </main>

            {/* Footer */}
            <footer className="border-t border-border">
                <div className="max-w-3xl mx-auto px-4 py-4 text-center">
                    <p className="text-xs text-muted-foreground">
                        Powered by{' '}
                        <a href="https://leepi.ai" className="text-primary hover:underline" target="_blank" rel="noopener noreferrer">
                            Leepi.ai
                        </a>
                        {' '}&mdash; AI for all your knowledge sources
                    </p>
                </div>
            </footer>
        </div>
    )
}
