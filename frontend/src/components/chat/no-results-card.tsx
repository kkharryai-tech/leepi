/**
 * No Results Card — shown when the RAG system has very low confidence.
 *
 * Two variants:
 * - 'card' (default): Full card with action buttons (legacy, used in standalone contexts)
 * - 'banner': Compact 1-line header rendered inside the message bubble,
 *   matching the low-confidence badge pattern. Context-aware copy based
 *   on whether the user has documents uploaded.
 */

import { SearchX, Upload, Globe, RefreshCw } from 'lucide-react'
import { cn } from '@/lib/utils'

interface NoResultsCardProps {
    /** Callback to open the document upload/selector */
    onUploadDocuments?: () => void
    /** Callback to enable web search */
    onEnableWebSearch?: () => void
    /** Whether web search is already enabled */
    webSearchEnabled?: boolean
    /** Whether the user has any documents in their knowledge base */
    hasDocuments?: boolean
    /** 'card' = full card replacing answer (legacy), 'banner' = compact inline header */
    variant?: 'card' | 'banner'
    className?: string
}

export function NoResultsCard({
    onUploadDocuments,
    onEnableWebSearch,
    webSearchEnabled,
    hasDocuments,
    variant = 'card',
    className,
}: NoResultsCardProps) {
    if (variant === 'banner') {
        return (
            <div className={cn("flex items-center gap-1.5 mb-2 pb-2 border-b border-amber-500/20", className)} data-testid="no-results-banner">
                <Globe className="w-3 h-3 text-amber-500 shrink-0" />
                <span className="text-[11px] font-medium text-amber-500">General answer</span>
                {hasDocuments ? (
                    <span className="text-[10px] text-muted-foreground">
                        &middot; Sources didn&apos;t match this query
                    </span>
                ) : onUploadDocuments ? (
                    <button
                        onClick={onUploadDocuments}
                        className="text-[10px] text-primary hover:underline transition-colors"
                    >
                        &middot; Add sources for cited answers
                    </button>
                ) : (
                    <span className="text-[10px] text-muted-foreground">
                        &middot; No sources available
                    </span>
                )}
            </div>
        )
    }

    return (
        <div
            className={cn(
                "rounded-xl border border-amber-500/30 bg-amber-500/5 p-4",
                className
            )}
        >
            <div className="flex items-start gap-3">
                <div className="p-2 rounded-lg bg-amber-500/10 shrink-0">
                    <SearchX className="w-5 h-5 text-amber-500" />
                </div>
                <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-foreground mb-1">
                        No relevant information found
                    </p>
                    <p className="text-xs text-muted-foreground mb-3">
                        I couldn&apos;t find enough relevant information in your sources to answer this accurately. Here are some things you can try:
                    </p>

                    <div className="flex flex-wrap gap-2">
                        {onUploadDocuments && (
                            <button
                                onClick={onUploadDocuments}
                                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-border bg-card text-foreground hover:bg-secondary hover:border-primary/40 transition-all"
                            >
                                <Upload className="w-3 h-3" />
                                Add sources
                            </button>
                        )}
                        {onEnableWebSearch && !webSearchEnabled && (
                            <button
                                onClick={onEnableWebSearch}
                                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-border bg-card text-foreground hover:bg-secondary hover:border-primary/40 transition-all"
                            >
                                <Globe className="w-3 h-3" />
                                Try web search
                            </button>
                        )}
                        <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs text-muted-foreground border border-border/50 bg-secondary/30">
                            <RefreshCw className="w-3 h-3" />
                            Try rephrasing your question
                        </div>
                    </div>
                </div>
            </div>
        </div>
    )
}
