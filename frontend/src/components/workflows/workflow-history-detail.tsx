'use client'

import { useCallback, useMemo, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Share2, Copy, X, Loader2 } from 'lucide-react'
import { toast } from 'sonner'
import { trackEvent } from '@/lib/analytics'
import { workflowApi, type WorkflowExecution, type OutputSection, type ShareResponse } from '@/lib/workflow-api'
import { useHotkey } from '@/hooks/use-hotkey'
import { ShortcutTooltip } from '@/components/ui/shortcut-tooltip'
import { useConfetti } from '@/components/ui/confetti-burst'
import { WorkflowProgressSteps } from './workflow-progress-steps'
import { SmartCardRenderer } from './smart-card-renderer'
import { ReportStatusBadge } from './report-status-badge'
import { ConfidenceShield } from './confidence-shield'
import { DownloadHub } from './download-hub'

interface WorkflowHistoryDetailProps {
    execution: WorkflowExecution
}

/** Render a single step result value with proper formatting. */
function StepValue({ value }: { value: any }) {
    if (typeof value === 'string') {
        return (
            <div className="prose prose-sm dark:prose-invert max-w-none">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>{value}</ReactMarkdown>
            </div>
        )
    }
    if (Array.isArray(value)) {
        return (
            <ul className="list-disc list-inside text-sm text-foreground space-y-0.5">
                {value.map((item, i) => (
                    <li key={i}>{typeof item === 'string' ? item : JSON.stringify(item)}</li>
                ))}
            </ul>
        )
    }
    if (typeof value === 'object' && value !== null) {
        return (
            <div className="space-y-1">
                {Object.entries(value).map(([k, v]) => (
                    <div key={k}>
                        <span className="text-xs font-medium text-muted-foreground">
                            {k.replace(/_/g, ' ')}:
                        </span>
                        <div className="prose prose-sm dark:prose-invert max-w-none ml-2">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                {typeof v === 'string' ? v : JSON.stringify(v, null, 2)}
                            </ReactMarkdown>
                        </div>
                    </div>
                ))}
            </div>
        )
    }
    return <p className="text-sm text-foreground">{String(value)}</p>
}

export function WorkflowHistoryDetail({ execution }: WorkflowHistoryDetailProps) {
    const stepNames = execution.checkpointState ? Object.keys(execution.checkpointState) : []

    // Share state
    const [shareData, setShareData] = useState<ShareResponse | null>(null)
    const [isSharing, setIsSharing] = useState(false)
    const [isRevoking, setIsRevoking] = useState(false)

    // Confetti on export success
    const { fire: fireConfetti, ConfettiComponent } = useConfetti()

    // Detect structured sections from generator step (SmartCardRenderer)
    const structuredSections = useMemo<OutputSection[] | null>(() => {
        if (!execution.checkpointState) return null
        const generatorStep = Object.values(execution.checkpointState)
            .find((step: any) => step?.structuredSections)
        return (generatorStep as any)?.structuredSections || null
    }, [execution.checkpointState])

    const handleShare = useCallback(async () => {
        setIsSharing(true)
        try {
            const res = await workflowApi.createShare(execution.id)
            setShareData(res)
            await navigator.clipboard.writeText(res.shareUrl)
            trackEvent('share_link_created', { type: 'workflow' })
            toast.success('Link copied!', { description: 'Anyone with this link can view your report.' })
        } catch {
            toast.error('Failed to create share link')
        } finally {
            setIsSharing(false)
        }
    }, [execution.id])

    const handleCopyLink = useCallback(async () => {
        if (!shareData) return
        await navigator.clipboard.writeText(shareData.shareUrl)
        toast.success('Link copied!', { description: 'Share URL is on your clipboard.' })
    }, [shareData])

    const handleRevoke = useCallback(async () => {
        setIsRevoking(true)
        try {
            await workflowApi.revokeShare(execution.id)
            setShareData(null)
            toast.success('Share link revoked')
        } catch {
            toast.error('Failed to revoke share link')
        } finally {
            setIsRevoking(false)
        }
    }, [execution.id])

    const hasStructuredOutput = structuredSections && structuredSections.length > 0
    const isCompleted = execution.status === 'completed'

    // Keyboard shortcuts
    useHotkey('mod+shift+s', handleShare, isCompleted && !shareData)
    // PDF hotkey removed — DownloadHub handles exports

    return (
        <div className="space-y-6 relative">
            <ConfettiComponent />
            {/* Header */}
            <div className="flex items-center justify-between">
                <div>
                    <h2 className="text-lg font-semibold text-foreground">
                        {execution.workflowName.replace(/_/g, ' ')}
                    </h2>
                    <p className="text-sm text-muted-foreground">
                        {execution.vertical} &middot; {new Date(execution.createdAt).toLocaleString()}
                    </p>
                </div>
                <div className="flex items-center gap-2">
                    {/* Share controls */}
                    {isCompleted && !shareData && (
                        <ShortcutTooltip shortcut="mod+shift+s" label="Share">
                            <button
                                onClick={handleShare}
                                disabled={isSharing}
                                className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg
                                           bg-primary/10 text-primary hover:bg-primary/15 transition-colors disabled:opacity-50"
                                data-testid="share-button"
                            >
                                {isSharing ? <Loader2 size={12} className="animate-spin" /> : <Share2 size={12} />}
                                Share
                            </button>
                        </ShortcutTooltip>
                    )}
                    {shareData && (
                        <>
                            <button
                                onClick={handleCopyLink}
                                className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg
                                           bg-primary/10 text-primary hover:bg-primary/15 transition-colors"
                                data-testid="copy-link-button"
                            >
                                <Copy size={12} />
                                Copy Link
                            </button>
                            <button
                                onClick={handleRevoke}
                                disabled={isRevoking}
                                className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg
                                           bg-red-100 text-red-600 hover:bg-red-200 dark:bg-red-900/30
                                           dark:text-red-400 dark:hover:bg-red-900/50 transition-colors disabled:opacity-50"
                            >
                                {isRevoking ? <Loader2 size={12} className="animate-spin" /> : <X size={12} />}
                                Revoke
                            </button>
                            <span className="text-xs text-muted-foreground">
                                {shareData.accessCount} views
                            </span>
                        </>
                    )}
                    <ReportStatusBadge status={execution.status} isShared={!!shareData} />
                </div>
            </div>

            {/* Confidence shield */}
            <ConfidenceShield documentIds={(execution as any).documentIds ?? execution.checkpointState?.document_ids} />

            {/* Progress — use step names from checkpoint keys */}
            <WorkflowProgressSteps
                currentStep={execution.stepsCompleted}
                stepsTotal={execution.stepsTotal}
                stepNames={stepNames.length > 0 ? stepNames : undefined}
            />

            {/* Error */}
            {execution.errorMessage && (
                <div className="p-4 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800" role="alert">
                    <p className="text-sm text-red-700 dark:text-red-300">{execution.errorMessage}</p>
                </div>
            )}

            {/* SmartCardRenderer for structured JSON output (top priority) — interactive */}
            {hasStructuredOutput && (
                <div className="space-y-4">
                    <h3 className="text-sm font-medium text-foreground">Results</h3>
                    <SmartCardRenderer
                        sections={structuredSections!}
                        onSectionUpdate={(sectionId, sectionData) => {
                            workflowApi.updateSection(execution.id, sectionId, sectionData).catch((err) => {
                                const detail = err?.response?.data?.detail || 'Your edits were not saved.'
                                toast.error('Failed to save changes', { description: detail })
                            })
                        }}
                    />
                </div>
            )}

            {/* Legacy: show only the final generator output from checkpoint_state */}
            {!structuredSections && execution.checkpointState && Object.keys(execution.checkpointState).length > 0 && (() => {
                const entries = Object.entries(execution.checkpointState)
                let generatorContent: string | null = null
                for (let i = entries.length - 1; i >= 0; i--) {
                    const val = entries[i][1] as any
                    if (val && typeof val === 'object' && 'content' in val && typeof val.content === 'string') {
                        generatorContent = val.content
                        break
                    }
                }
                if (!generatorContent) return null
                return (
                    <div className="space-y-4">
                        <h3 className="text-sm font-medium text-foreground">Results</h3>
                        <div className="prose prose-sm dark:prose-invert max-w-none">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{generatorContent}</ReactMarkdown>
                        </div>
                    </div>
                )
            })()}

            {/* Export bar */}
            {isCompleted && (
                <div className="flex items-center gap-3 pt-4 border-t border-border">
                    <DownloadHub
                        executionId={execution.id}
                        hasSections={!!hasStructuredOutput}
                        data={execution.checkpointState ?? undefined}
                        workflowName={execution.workflowName}
                        onSuccess={fireConfetti}
                    />
                </div>
            )}

            {/* Metadata */}
            <div className="text-xs text-muted-foreground space-y-1">
                <p>Report ID: {execution.id}</p>
                {execution.executionTimeMs && (
                    <p>Duration: {(execution.executionTimeMs / 1000).toFixed(1)}s</p>
                )}
                <p>Steps: {execution.stepsCompleted}/{execution.stepsTotal}</p>
                <p>Updated: {new Date(execution.updatedAt).toLocaleString()}</p>
            </div>
        </div>
    )
}
