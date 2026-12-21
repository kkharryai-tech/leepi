/**
 * GenerateAndRunResults — Inline results view for the generate-and-run flow.
 *
 * Shows generation progress, execution progress, results via SmartCardRenderer,
 * and action buttons (Back, Run Again, Share).
 *
 * Extracted from workflow-builder.tsx.
 */

import { useState, useCallback } from 'react'
import { useRouter } from 'next/navigation'
import { ChevronLeft, Loader2, Play, X, CheckCircle2, Share2, Copy, MessageSquare } from 'lucide-react'
import { toast } from 'sonner'
import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { useChat } from '@/stores/chat-store'
import { workflowApi, type ShareResponse } from '@/lib/workflow-api'
import { useHotkey } from '@/hooks/use-hotkey'
import { ShortcutTooltip } from '@/components/ui/shortcut-tooltip'
import { ResultDisplay } from './result-display'
import { cleanDisplayName } from './types'

export function GenerateAndRunResults() {
    const router = useRouter()
    const {
        generateAndRunState: state,
        runAgain,
        backToLanding,
    } = useWorkflowBuilderStore()

    const [shareData, setShareData] = useState<ShareResponse | null>(null)
    const [isSharing, setIsSharing] = useState(false)

    const handleShare = useCallback(async () => {
        if (!state.executionId) return
        setIsSharing(true)
        try {
            const res = await workflowApi.createShare(state.executionId)
            setShareData(res)
            await navigator.clipboard.writeText(res.shareUrl)
            toast.success('Link copied!', { description: 'Anyone with this link can view your report.' })
        } catch {
            toast.error('Failed to create share link')
        } finally {
            setIsSharing(false)
        }
    }, [state.executionId])

    const handleCopyLink = useCallback(async () => {
        if (!shareData) return
        await navigator.clipboard.writeText(shareData.shareUrl)
        toast.success('Link copied!', { description: 'Share URL is on your clipboard.' })
    }, [shareData])

    const isDone = state.phase === 'done' || state.phase === 'error'
    useHotkey('mod+enter', runAgain, isDone)
    useHotkey('mod+shift+s', handleShare, state.phase === 'done' && !!state.executionId && !shareData)

    return (
        <div className="flex-1 overflow-y-auto flex flex-col items-center px-3 py-6 sm:px-6 sm:py-10 bg-muted/30">
            <div className="w-full max-w-2xl">
                {/* Header */}
                <div className="mb-6">
                    <button
                        onClick={backToLanding}
                        className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors mb-4"
                    >
                        <ChevronLeft size={14} />
                        Back to Studio
                    </button>
                    {state.workflowName && (
                        <h2 className="text-xl font-bold text-foreground">
                            {cleanDisplayName(state.workflowName)}
                        </h2>
                    )}
                </div>

                {/* Generating phase */}
                {state.phase === 'generating' && (
                    <div className="py-16 text-center space-y-4">
                        <Loader2 size={32} className="animate-spin text-primary mx-auto" />
                        <div className="text-sm font-medium text-foreground">Generating...</div>
                        <div className="text-xs text-muted-foreground">
                            Analyzing your prompt and building the pipeline
                        </div>
                    </div>
                )}

                {/* Running phase */}
                {state.phase === 'running' && (
                    <div className="py-16 text-center space-y-4">
                        <Loader2 size={32} className="animate-spin text-primary mx-auto" />
                        <div className="text-sm font-medium text-foreground">Running...</div>
                        {state.progress.total > 0 && (
                            <>
                                <div className="w-full max-w-64 mx-auto h-2 bg-muted rounded-full overflow-hidden">
                                    <div
                                        className="h-full bg-primary rounded-full transition-all duration-500"
                                        style={{ width: `${Math.round((state.progress.current / state.progress.total) * 100)}%` }}
                                    />
                                </div>
                                <div className="text-xs text-muted-foreground">
                                    Step {state.progress.current} of {state.progress.total}
                                </div>
                            </>
                        )}
                        {state.reasoning && (
                            <div className="text-xs text-muted-foreground/70 max-w-md mx-auto mt-2">
                                {state.reasoning}
                            </div>
                        )}
                    </div>
                )}

                {/* Done phase — show results */}
                {state.phase === 'done' && state.resultData && (
                    <div className="space-y-6">
                        <ResultDisplay data={state.resultData} executionId={state.executionId} documentIds={state.documentIds} />

                        {/* Auto-saved indicator */}
                        {state.customWorkflowId && state.workflowName && (
                            <div className="text-xs text-muted-foreground flex items-center gap-1.5">
                                <CheckCircle2 size={12} className="text-green-500" />
                                Saved as &quot;{cleanDisplayName(state.workflowName)}&quot;
                            </div>
                        )}
                    </div>
                )}

                {/* Error phase */}
                {state.phase === 'error' && (
                    <div className="py-16 text-center space-y-4">
                        <X size={32} className="text-destructive mx-auto" />
                        <div className="text-sm font-medium text-foreground">Something went wrong</div>
                        <div className="text-xs text-muted-foreground max-w-sm mx-auto">{state.errorMsg}</div>
                    </div>
                )}

                {/* Action buttons — shown after generating/running is done or errored */}
                {(state.phase === 'done' || state.phase === 'error') && (
                    <div className="flex items-center gap-3 mt-8 pt-6 border-t border-border">
                        <button
                            onClick={backToLanding}
                            className="px-4 py-2 rounded-xl text-xs font-medium text-muted-foreground
                                       hover:bg-muted transition-colors"
                        >
                            Back
                        </button>
                        <ShortcutTooltip shortcut="mod+enter" label="Run Again">
                            <button
                                onClick={runAgain}
                                className="px-4 py-2 rounded-xl text-xs font-medium bg-primary/10 text-primary
                                           hover:bg-primary/15 flex items-center gap-1.5 transition-colors"
                                data-testid="run-again-button"
                            >
                                <Play size={12} />
                                Run Again
                            </button>
                        </ShortcutTooltip>
                        {state.phase === 'done' && state.executionId && !shareData && (
                            <ShortcutTooltip shortcut="mod+shift+s" label="Share">
                                <button
                                    onClick={handleShare}
                                    disabled={isSharing}
                                    className="px-4 py-2 rounded-xl text-xs font-medium bg-primary/10 text-primary
                                               hover:bg-primary/15 flex items-center gap-1.5 transition-colors disabled:opacity-50"
                                >
                                    {isSharing ? <Loader2 size={12} className="animate-spin" /> : <Share2 size={12} />}
                                    Share
                                </button>
                            </ShortcutTooltip>
                        )}
                        {shareData && (
                            <button
                                onClick={handleCopyLink}
                                className="px-4 py-2 rounded-xl text-xs font-medium bg-primary/10 text-primary
                                           hover:bg-primary/15 flex items-center gap-1.5 transition-colors"
                            >
                                <Copy size={12} />
                                Copy Link
                            </button>
                        )}
                        {state.phase === 'done' && (
                            <button
                                onClick={() => {
                                    // Pre-select the same documents in chat for RAG scoping
                                    if (state.documentIds.length > 0) {
                                        useChat.getState().setSelectedDocumentIds(state.documentIds)
                                    }
                                    // Build a follow-up query referencing the workflow
                                    const name = state.workflowName ? cleanDisplayName(state.workflowName) : ''
                                    const q = state.prompt
                                        ? `Follow up on my "${name}" results: ${state.prompt}`
                                        : ''
                                    router.push(q ? `/chat?q=${encodeURIComponent(q)}` : '/chat')
                                }}
                                className="px-4 py-2 rounded-xl text-xs font-medium bg-secondary text-muted-foreground
                                           hover:bg-secondary/80 hover:text-foreground flex items-center gap-1.5 transition-colors ml-auto"
                            >
                                <MessageSquare size={12} />
                                Ask in Chat
                            </button>
                        )}
                    </div>
                )}
            </div>
        </div>
    )
}
