/**
 * Message Bubble - Modern Chat Message
 *
 * Features:
 * - Animated entry
 * - Citation badges with hover preview
 * - Copy button
 * - Feedback buttons (thumbs up/down)
 * - Better markdown rendering
 * - Confidence-aware rendering:
 *   - Very low confidence → NoResultsCard with action buttons
 *   - Low confidence → Amber badge + suggested questions
 *   - Normal → Standard message bubble
 */

import { useState, useCallback, useMemo, memo, lazy, Suspense } from 'react'
import { SourceAttribution } from '@/types/citations'
import { motion } from 'framer-motion'
import { Message } from "@/types/chat"
import { useSubmitFeedback } from '@/hooks/mutations/use-chat-mutations'
import { trackEvent } from '@/lib/analytics'
import { cn } from "@/lib/utils"
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
    User,
    Bot,
    Copy,
    Check,
    ThumbsUp,
    ThumbsDown,
    FileText,
    Globe,
} from 'lucide-react'
import { ResponseWithCitations } from '@/components/citations'
import { SourceDetailRow } from '@/components/citations/CitationPopover'
import { Popover, PopoverTrigger, PopoverContent } from '@/components/ui/popover'
import { NoResultsCard } from './no-results-card'
import { SuggestedQuestions } from './suggested-questions'
import { StudioSuggestionPill } from './studio-suggestion-pill'
import { getConfidenceTier } from '@/config/chat-confidence'
import type { StudioSuggestion } from '@/lib/studio-suggestion-classifier'

// Lazy load SmartCardRenderer — avoids loading Recharts for every chat message
const LazySmartCardRenderer = lazy(() =>
    import('@/components/workflows/smart-card-renderer').then(m => ({ default: m.SmartCardRenderer }))
)

function SmartCardSections({ sections }: { sections: NonNullable<Message['structuredSections']> }) {
    // Cast to OutputSection[] — backend sends string type, SmartCardRenderer expects union literal
    const typedSections = sections as import('@/lib/workflow-api').OutputSection[]
    return (
        <div className="mt-4 border-t border-border/50 pt-4">
            <Suspense fallback={<div className="text-xs text-muted-foreground">Loading...</div>}>
                <LazySmartCardRenderer sections={typedSections} />
            </Suspense>
        </div>
    )
}

interface MessageBubbleProps {
    message: Message
    isLatest?: boolean
    /** Callback to open document upload/selector (for NoResultsCard) */
    onUploadDocuments?: () => void
    /** Callback to enable web search (for NoResultsCard) */
    onEnableWebSearch?: () => void
    /** Whether web search is currently enabled */
    webSearchEnabled?: boolean
    /** Callback to send a suggested question */
    onSendMessage?: (content: string) => void
    /** Whether the user has any documents in their knowledge base */
    hasDocuments?: boolean
    /** Studio suggestion to show below latest assistant message */
    studioSuggestion?: StudioSuggestion | null
    /** Currently selected document IDs (forwarded to pill for context) */
    selectedDocumentIds?: string[]
    /** Optional class name for the wrapper, used for external animations (like stagger) */
    className?: string
}

export const MessageBubble = memo(function MessageBubble({
    message,
    isLatest,
    onUploadDocuments,
    onEnableWebSearch,
    webSearchEnabled,
    onSendMessage,
    hasDocuments,
    studioSuggestion,
    selectedDocumentIds,
    className,
}: MessageBubbleProps) {
    const isUser = message.role === 'user'
    const [copied, setCopied] = useState(false)
    const [isSubmitting, setIsSubmitting] = useState(false)
    const submitFeedbackMutation = useSubmitFeedback()

    const handleCopy = async () => {
        await navigator.clipboard.writeText(message.content)
        setCopied(true)
        setTimeout(() => setCopied(false), 2000)
    }

    const handleFeedback = useCallback(async (rating: 1 | -1) => {
        if (isSubmitting) return
        setIsSubmitting(true)
        try {
            await submitFeedbackMutation.mutateAsync({ messageId: message.id, rating })
            trackEvent('chat_feedback_submitted', { rating })
        } finally {
            setIsSubmitting(false)
        }
    }, [isSubmitting, submitFeedbackMutation, message.id])

    const confidenceTier = useMemo(() => {
        if (isUser) return 'normal'
        return getConfidenceTier(
            message.confidenceScore,
            message.content,
            message.sources?.length || 0,
        )
    }, [isUser, message.confidenceScore, message.content, message.sources])

    const dedupedSources = useMemo(() => {
        if (!message.sources || message.sources.length === 0) return []
        const seen = new Map<string, SourceAttribution>()
        const result: SourceAttribution[] = []
        for (const source of message.sources) {
            const key = source.documentId || `__no_id_${result.length}`
            if (!seen.has(key)) {
                seen.set(key, { ...source })
                result.push(seen.get(key)!)
            }
        }
        return result
    }, [message.sources])

    const isNoResults = confidenceTier === 'no_results'
    const isLowConfidence = confidenceTier === 'low'

    return (
        <div
            className={cn(
                "flex gap-2 mb-4 sm:gap-3 sm:mb-6",
                isUser ? "flex-row-reverse" : "flex-row",
                className
            )}
        >
            {/* Avatar */}
            <motion.div
                initial={{ scale: 0 }}
                animate={{ scale: 1 }}
                transition={{ type: "spring" as const, stiffness: 400, damping: 20 }}
                className={cn(
                    "w-6 h-6 sm:w-8 sm:h-8 rounded-full flex items-center justify-center shrink-0",
                    isUser
                        ? "bg-primary text-primary-foreground"
                        : "bg-gradient-to-br from-primary/20 to-primary/5 text-primary"
                )}
            >
                {isUser ? (
                    <User className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
                ) : (
                    <Bot className="w-3.5 h-3.5 sm:w-4 sm:h-4" />
                )}
            </motion.div>

            {/* Message Content */}
            <div className={cn("flex flex-col max-w-[88%] sm:max-w-[80%]", isUser ? "items-end" : "items-start")}>
                {/* Bubble — always shown */}
                <div
                    data-testid="message-bubble"
                    className={cn(
                        "rounded-2xl px-3 py-2.5 sm:px-4 sm:py-3 text-sm shadow-sm",
                        isUser
                            ? "bg-primary text-primary-foreground rounded-br-sm"
                            : "bg-card text-card-foreground border border-border rounded-bl-sm",
                        !isUser && isNoResults && "border-amber-500/30"
                    )}
                >
                    {/* No results indicator — inline header inside bubble */}
                    {!isUser && isNoResults && (
                        <NoResultsCard
                            variant="banner"
                            hasDocuments={hasDocuments}
                            onUploadDocuments={onUploadDocuments}
                        />
                    )}

                    {/* Web search indicator — subtle, matches app theme */}
                    {!isUser && dedupedSources.length > 0 && dedupedSources.every(s => s.type === 'web') && (
                        <div className="flex items-center gap-1.5 mb-2 pb-1.5 border-b border-border/50">
                            <Globe className="w-3 h-3 text-primary/70 shrink-0" />
                            <span className="text-[11px] font-medium text-muted-foreground">
                                Web
                            </span>
                            <span className="text-[10px] text-muted-foreground/60">
                                &middot; sourced from the internet
                            </span>
                        </div>
                    )}

                    {isUser ? (
                        <div className={cn(
                            "prose max-w-none break-words prose-invert",
                            "prose-sm prose-p:my-1 prose-headings:mt-2 prose-headings:mb-1"
                        )}>
                            <ReactMarkdown
                                remarkPlugins={[remarkGfm]}
                                components={{
                                    p: ({ children }) => <p className="mb-2 last:mb-0">{children}</p>,
                                    ul: ({ children }) => <ul className="my-2 ml-4 list-disc">{children}</ul>,
                                    ol: ({ children }) => <ol className="my-2 ml-4 list-decimal">{children}</ol>,
                                    li: ({ children }) => <li className="my-0.5">{children}</li>,
                                    code: ({ className, children }) => {
                                        const isInline = !className
                                        return isInline ? (
                                            <code className="px-1.5 py-0.5 rounded bg-muted text-foreground font-mono text-xs">
                                                {children}
                                            </code>
                                        ) : (
                                            <code className={className}>{children}</code>
                                        )
                                    },
                                }}
                            >
                                {message.content}
                            </ReactMarkdown>
                        </div>
                    ) : (
                        <ResponseWithCitations
                            response={message.content}
                            sources={message.sources || []}
                        />
                    )}
                </div>

                {/* Sources — compact favicon row (deduplicated by documentId) */}
                {!isUser && dedupedSources.length > 0 && (
                    <Popover>
                        <PopoverTrigger asChild>
                            <button className="flex items-center gap-2 mt-3 pt-3 border-t border-border/50 hover:opacity-80 transition-opacity cursor-pointer w-full">
                                <div className="flex -space-x-1.5">
                                    {dedupedSources.slice(0, 5).map((source, idx) => (
                                        <div
                                            key={idx}
                                            className="w-5 h-5 rounded-full bg-secondary border-2 border-card flex items-center justify-center"
                                        >
                                            {source.type === 'web'
                                                ? <Globe className="h-2.5 w-2.5 text-primary" />
                                                : <FileText className="h-2.5 w-2.5 text-muted-foreground" />}
                                        </div>
                                    ))}
                                </div>
                                <span className="text-xs text-muted-foreground">
                                    {dedupedSources.length} source{dedupedSources.length !== 1 ? 's' : ''}
                                </span>
                            </button>
                        </PopoverTrigger>
                        <PopoverContent className="w-80 p-0" sideOffset={5}>
                            <div className="max-h-[300px] overflow-y-auto divide-y divide-border">
                                {dedupedSources.map((source, idx) => (
                                    <SourceDetailRow key={idx} source={source} />
                                ))}
                            </div>
                        </PopoverContent>
                    </Popover>
                )}

                {/* Low confidence — subtle footer */}
                {!isUser && isLowConfidence && (
                    <div className="flex items-center gap-1.5 mt-2 px-1">
                        <span className="w-1.5 h-1.5 rounded-full bg-muted-foreground/50 shrink-0" />
                        <span className="text-[10px] text-muted-foreground">
                            Answer may have limited source coverage
                        </span>
                    </div>
                )}

                {/* Suggested Questions — shown for low confidence or when backend provides them */}
                {!isUser && isLowConfidence && onSendMessage && message.suggestedQuestions && message.suggestedQuestions.length > 0 && (
                    <SuggestedQuestions
                        questions={message.suggestedQuestions}
                        onSelect={onSendMessage}
                    />
                )}

                {/* SmartCard Structured Sections */}
                {!isUser && message.structuredSections && message.structuredSections.length > 0 && (
                    <SmartCardSections sections={message.structuredSections} />
                )}

                {/* Metadata Footer (dev-only) */}
                {process.env.NEXT_PUBLIC_SHOW_CHAT_METADATA === 'true' && !isUser && message.metadataJson && (
                    <div className="flex items-center gap-3 mt-2 px-1">
                        {message.metadataJson.latencyMs !== undefined && (
                            <span className="text-[10px] text-muted-foreground">
                                {message.metadataJson.latencyMs >= 1000
                                    ? `${(message.metadataJson.latencyMs / 1000).toFixed(1)}s`
                                    : `${message.metadataJson.latencyMs}ms`}
                            </span>
                        )}
                        {message.confidenceScore !== undefined && (
                            <span className="text-[10px] text-muted-foreground">
                                {(message.confidenceScore * 100).toFixed(0)}% confidence
                            </span>
                        )}
                        {message.metadataJson.strategy && (
                            <span className="text-[10px] text-muted-foreground capitalize">
                                {message.metadataJson.strategy.replace('_', ' ')}
                            </span>
                        )}
                        {message.tokensUsed !== undefined && message.tokensUsed > 0 && (
                            <span className="text-[10px] text-muted-foreground">
                                {message.tokensUsed} tokens
                            </span>
                        )}
                    </div>
                )}

                {/* Actions */}
                {!isUser && (
                    <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={{ delay: 0.3 }}
                        className="flex items-center gap-1 mt-2"
                    >
                        {/* Copy */}
                        <button
                            onClick={handleCopy}
                            className="p-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
                            title="Copy message"
                        >
                            {copied ? (
                                <Check className="w-3.5 h-3.5 text-green-500" />
                            ) : (
                                <Copy className="w-3.5 h-3.5" />
                            )}
                        </button>

                        {/* Feedback */}
                        <button
                            onClick={() => handleFeedback(1)}
                            disabled={isSubmitting}
                            className={cn(
                                "p-1.5 rounded-lg transition-colors",
                                message.feedbackRating === 1
                                    ? "text-green-500 bg-green-500/10"
                                    : "text-muted-foreground hover:text-foreground hover:bg-secondary",
                                isSubmitting && "opacity-50 cursor-not-allowed"
                            )}
                            aria-label="Thumbs up"
                            data-testid="feedback-thumbs-up"
                        >
                            <ThumbsUp className="w-3.5 h-3.5" />
                        </button>
                        <button
                            onClick={() => handleFeedback(-1)}
                            disabled={isSubmitting}
                            className={cn(
                                "p-1.5 rounded-lg transition-colors",
                                message.feedbackRating === -1
                                    ? "text-red-500 bg-red-500/10"
                                    : "text-muted-foreground hover:text-foreground hover:bg-secondary",
                                isSubmitting && "opacity-50 cursor-not-allowed"
                            )}
                            aria-label="Thumbs down"
                            data-testid="feedback-thumbs-down"
                        >
                            <ThumbsDown className="w-3.5 h-3.5" />
                        </button>

                        {/* Timestamp */}
                        <span className="text-[10px] text-muted-foreground ml-2">
                            {new Date(message.createdAt || Date.now()).toLocaleTimeString([], {
                                hour: '2-digit',
                                minute: '2-digit'
                            })}
                        </span>
                    </motion.div>
                )}

                {/* Studio Suggestion Pill — shown on latest assistant message only */}
                {!isUser && isLatest && studioSuggestion && (
                    <StudioSuggestionPill
                        suggestion={studioSuggestion}
                        selectedDocumentIds={selectedDocumentIds ?? []}
                    />
                )}

                {/* User message timestamp */}
                {isUser && (
                    <span className="text-[10px] text-muted-foreground mt-1 px-1">
                        {new Date(message.createdAt || Date.now()).toLocaleTimeString([], {
                            hour: '2-digit',
                            minute: '2-digit'
                        })}
                    </span>
                )}
            </div>
        </div>
    )
})
