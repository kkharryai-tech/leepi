'use client'

/**
 * Minimal embed page for iframe embedding.
 * No header/nav — just content + "Powered by Leepi" footer bar.
 * Sets X-Frame-Options: ALLOWALL via backend /embed endpoint.
 */

import { useEffect, useState } from 'react'
import { useParams } from 'next/navigation'
import { SmartCardRenderer } from '@/components/workflows/smart-card-renderer'
import { workflowApi, type SharedExecutionResponse, type OutputSection } from '@/lib/workflow-api'
import { ArrowRight } from 'lucide-react'

export default function EmbedPage() {
    const params = useParams<{ token: string }>()
    const [data, setData] = useState<SharedExecutionResponse | null>(null)
    const [isLoading, setIsLoading] = useState(true)

    useEffect(() => {
        if (!params.token) return

        const load = async () => {
            try {
                const result = await workflowApi.getSharedExecution(params.token)
                setData(result)
            } catch {
                // Silently fail in embed context
            } finally {
                setIsLoading(false)
            }
        }

        load()
    }, [params.token])

    if (isLoading) {
        return (
            <div className="flex items-center justify-center min-h-[400px]">
                <div className="animate-spin rounded-full h-6 w-6 border-b-2 border-primary" />
            </div>
        )
    }

    if (!data) {
        return (
            <div className="flex items-center justify-center min-h-[400px] text-muted-foreground text-sm">
                Content not available
            </div>
        )
    }

    const sections = (data.sections || []) as OutputSection[]

    return (
        <div className="flex flex-col min-h-screen">
            {/* Content */}
            <main className="flex-1 px-4 py-6 max-w-4xl mx-auto w-full">
                {sections.length > 0 && (
                    <SmartCardRenderer sections={sections} />
                )}
            </main>

            {/* Powered by bar — fixed bottom */}
            <footer className="sticky bottom-0 border-t border-border bg-background/95 backdrop-blur">
                <div className="max-w-4xl mx-auto px-4 py-2.5 flex items-center justify-between">
                    <span className="text-[11px] text-muted-foreground">
                        Powered by{' '}
                        <a
                            href="https://leepi.ai?utm_source=embed&utm_medium=widget"
                            target="_blank"
                            rel="noopener noreferrer"
                            className="font-medium text-primary hover:underline"
                        >
                            Leepi.ai
                        </a>
                    </span>
                    <a
                        href={`https://leepi.ai/register?utm_source=embed&utm_medium=widget&utm_content=${params.token}`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 px-3 py-1 rounded-md bg-primary text-primary-foreground
                            text-[11px] font-medium hover:bg-primary/90 transition-colors"
                    >
                        Create your own <ArrowRight className="w-3 h-3" />
                    </a>
                </div>
            </footer>
        </div>
    )
}
