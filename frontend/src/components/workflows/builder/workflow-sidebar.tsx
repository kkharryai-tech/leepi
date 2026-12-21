/**
 * Workflow Sidebar — Saved custom workflows list.
 *
 * Mirrors ChatSessionsPanel pattern:
 * - Header with count (uses totalCount from server when available)
 * - ScrollArea list with server-side "Load more" pagination
 * - Empty state when no workflows
 * - Always visible on desktop (lg+), dropdown on mobile
 */

import { useState } from 'react'
import { Loader2, ChevronDown, Trash2 } from 'lucide-react'
import { cn } from '@/lib/utils'
import { ScrollArea } from '@/components/ui/scroll-area'
import { EmptyStateIllustration } from '@/components/ui/empty-state-illustration'
import type { CustomWorkflow } from '@/lib/workflow-api'
import { cleanDisplayName } from './types'

/** Vertical category → dot color mapping. */
const VERTICAL_COLORS: Record<string, string> = {
    healthcare: 'bg-lavender-300',
    legal: 'bg-blue-400',
    research: 'bg-violet-400',
    finance: 'bg-primary',
    student: 'bg-peach-300',
    ecommerce: 'bg-primary',
    real_estate: 'bg-blue-400',
    personal: 'bg-lavender-300',
    custom: 'bg-primary',
}

interface WorkflowSidebarProps {
    workflows: CustomWorkflow[]
    isLoading: boolean
    onSelectWorkflow: (id: string) => void
    onDeleteWorkflow: (id: string) => void
    hasMore?: boolean
    onLoadMore?: () => void
    totalCount?: number
    className?: string
}

function formatRelativeTime(dateString: string | null): string {
    if (!dateString) return ''
    const diffMs = Date.now() - new Date(dateString).getTime()
    const mins = Math.floor(diffMs / 60000)
    if (mins < 1) return 'Just now'
    if (mins < 60) return `${mins}m ago`
    const hrs = Math.floor(diffMs / 3600000)
    if (hrs < 24) return `${hrs}h ago`
    const days = Math.floor(diffMs / 86400000)
    if (days < 7) return `${days}d ago`
    return new Date(dateString).toLocaleDateString()
}

function getStepCount(workflow: CustomWorkflow): number {
    // Slim response provides stepCount directly; fall back to definition.steps
    if ('stepCount' in workflow && typeof (workflow as any).stepCount === 'number') {
        return (workflow as any).stepCount
    }
    const def = workflow.definition
    if (def && Array.isArray(def.steps)) return def.steps.length
    return 0
}

export function WorkflowSidebar({
    workflows,
    isLoading,
    onSelectWorkflow,
    onDeleteWorkflow,
    hasMore,
    onLoadMore,
    totalCount,
    className,
}: WorkflowSidebarProps) {
    const displayCount = totalCount ?? workflows.length

    return (
        <aside className={cn('flex flex-col h-full w-full min-w-0', className)} data-testid="workflow-sidebar">
            {/* Header */}
            <div className="px-4 py-3 border-b border-border">
                <div className="flex items-center justify-between">
                    <h2 className="font-semibold text-foreground text-sm">My Creations</h2>
                    <span className="text-xs text-muted-foreground">{displayCount}</span>
                </div>
            </div>

            {/* List */}
            <ScrollArea className="flex-1">
                <div className="p-3 space-y-1">
                    {isLoading ? (
                        <div className="flex items-center justify-center py-8">
                            <Loader2 className="w-5 h-5 text-muted-foreground animate-spin" />
                        </div>
                    ) : workflows.length === 0 ? (
                        <div className="text-center py-8" data-testid="sidebar-empty-state">
                            <EmptyStateIllustration variant="workflows" className="mb-2" />
                            <p className="text-sm text-muted-foreground font-display">Nothing saved yet</p>
                            <p className="text-xs text-muted-foreground mt-1">
                                Describe what you need above to create one
                            </p>
                        </div>
                    ) : (
                        <>
                            {workflows.map((wf) => (
                                <SidebarItem
                                    key={wf.id}
                                    workflow={wf}
                                    onSelect={() => onSelectWorkflow(wf.id)}
                                    onDelete={() => onDeleteWorkflow(wf.id)}
                                />
                            ))}
                            {hasMore && onLoadMore && (
                                <button
                                    onClick={onLoadMore}
                                    className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs text-muted-foreground hover:text-foreground hover:bg-secondary/50 transition-colors mt-1"
                                    data-testid="sidebar-load-more"
                                >
                                    <ChevronDown className="w-3.5 h-3.5" />
                                    Load more
                                </button>
                            )}
                        </>
                    )}
                </div>
            </ScrollArea>
        </aside>
    )
}

/* ──────────────────── Sidebar Item ──────────────────── */

function SidebarItem({
    workflow,
    onSelect,
    onDelete,
}: {
    workflow: CustomWorkflow
    onSelect: () => void
    onDelete: () => void
}) {
    const [hovering, setHovering] = useState(false)
    const steps = getStepCount(workflow)
    const dotColor = VERTICAL_COLORS[workflow.vertical] || 'bg-muted-foreground'

    return (
        <div
            className="group relative w-full text-left px-3 py-2.5 rounded-lg text-sm transition-colors
                       text-foreground/80 hover:bg-secondary/50 border border-transparent cursor-pointer"
            onClick={onSelect}
            onMouseEnter={() => setHovering(true)}
            onMouseLeave={() => setHovering(false)}
            data-testid="sidebar-workflow-item"
        >
            <p className="font-medium truncate pr-6">
                {cleanDisplayName(workflow.name)}
            </p>
            <div className="flex items-center gap-2 mt-0.5">
                <span className={cn('w-1.5 h-1.5 rounded-full shrink-0', dotColor)} />
                <span className="text-xs text-muted-foreground truncate">
                    {steps > 0 && `${steps} step${steps !== 1 ? 's' : ''}`}
                    {steps > 0 && workflow.vertical && ' · '}
                    {workflow.vertical}
                </span>
                <span className="text-xs text-muted-foreground ml-auto shrink-0">
                    {formatRelativeTime(workflow.created_at)}
                </span>
            </div>

            {/* Delete button — visible on hover */}
            {hovering && (
                <button
                    onClick={(e) => {
                        e.stopPropagation()
                        onDelete()
                    }}
                    className="absolute top-2.5 right-2 p-1 rounded-md text-muted-foreground
                               hover:text-destructive hover:bg-destructive/10 transition-colors"
                    title="Delete workflow"
                    data-testid="sidebar-delete-btn"
                >
                    <Trash2 className="w-3.5 h-3.5" />
                </button>
            )}
        </div>
    )
}
