'use client'

/**
 * Public workflow share page.
 * Displays a shared workflow execution result without authentication.
 * Fetches data via public endpoint GET /api/v1/workflows/shared/{token}.
 */

import { useEffect, useState } from 'react'
import { useParams } from 'next/navigation'
import { SmartCardRenderer } from '@/components/workflows/smart-card-renderer'
import { DownloadHub } from '@/components/workflows/download-hub'
import { ShareButtons } from '@/components/share/share-buttons'
import { EmbedCode } from '@/components/share/embed-code'
import { workflowApi, type SharedExecutionResponse, type OutputSection } from '@/lib/workflow-api'

export default function SharedWorkflowPage() {
    const params = useParams<{ token: string }>()
    const [data, setData] = useState<SharedExecutionResponse | null>(null)
    const [isLoading, setIsLoading] = useState(true)
    const [error, setError] = useState<{ status: number; message: string } | null>(null)

    useEffect(() => {
        if (!params.token) return

        const load = async () => {
            try {
                const result = await workflowApi.getSharedExecution(params.token)
                setData(result)
            } catch (err: any) {
                const status = err?.message?.includes('410') ? 410
                    : err?.message?.includes('404') ? 404
                    : 500
                const message = status === 410
                    ? 'This share link has expired.'
                    : status === 404
                    ? 'Share link not found or has been revoked.'
                    : 'Failed to load shared result.'
                setError({ status, message })
            } finally {
                setIsLoading(false)
            }
        }
        load()
    }, [params.token])

    // Loading skeleton
    if (isLoading) {
        return (
            <div className="space-y-4">
                <div className="h-8 w-64 bg-muted rounded animate-pulse" />
                <div className="h-4 w-48 bg-muted rounded animate-pulse" />
                <div className="h-96 bg-muted rounded-lg animate-pulse" />
            </div>
        )
    }

    // Error states
    if (error) {
        return (
            <div className="py-20 text-center space-y-4">
                <div className="text-4xl font-bold text-muted-foreground">{error.status}</div>
                <p className="text-sm text-muted-foreground">{error.message}</p>
                <a href="https://leepi.ai" className="text-sm text-primary hover:underline">
                    Go to Leepi.ai
                </a>
            </div>
        )
    }

    if (!data) return null

    const sections = data.sections as OutputSection[] | undefined

    return (
        <div className="space-y-6">
            {/* Header */}
            <div>
                <h1 className="text-xl font-bold text-foreground">
                    {data.workflowName.replace(/_/g, ' ')}
                </h1>
                <p className="text-sm text-muted-foreground mt-1">
                    {data.vertical}
                    {data.executionTimeMs ? ` \u00B7 ${(data.executionTimeMs / 1000).toFixed(1)}s` : ''}
                    {data.createdAt ? ` \u00B7 ${new Date(data.createdAt).toLocaleDateString()}` : ''}
                </p>
            </div>

            {/* Sections via SmartCardRenderer */}
            {sections && sections.length > 0 && (
                <SmartCardRenderer sections={sections} />
            )}

            {/* No sections fallback */}
            {(!sections || sections.length === 0) && data.inputQuery && (
                <div className="p-6 rounded-lg border border-border bg-muted/30">
                    <p className="text-sm text-muted-foreground">{data.inputQuery}</p>
                </div>
            )}

            {/* Share + Export */}
            {sections && sections.length > 0 && (
                <div className="space-y-3 pt-4 border-t border-border">
                    <ShareButtons
                        url={typeof window !== 'undefined' ? window.location.href : `https://leepi.ai/share/${params.token}`}
                        title={data.workflowName?.replace(/_/g, ' ') || 'Nano-App'}
                    />
                    <div className="flex items-center gap-3">
                        <DownloadHub
                            shareToken={params.token}
                            hasSections={true}
                            workflowName={data.workflowName}
                        />
                        <EmbedCode token={params.token} />
                    </div>
                </div>
            )}

            {/* Inline CTA */}
            <div className="pt-6 text-center border-t border-border">
                <a
                    href="/register?utm_source=share&utm_medium=inline"
                    className="text-xs font-medium text-primary hover:underline"
                >
                    Create your own nano-app — free →
                </a>
            </div>
        </div>
    )
}
