'use client'

import Link from 'next/link'
import type { WorkflowExecution } from '@/lib/workflow-api'
import { EmptyStateIllustration } from '@/components/ui/empty-state-illustration'
import { ReportStatusBadge } from './report-status-badge'

interface WorkflowHistoryListProps {
    executions: WorkflowExecution[]
    isLoading: boolean
    /** Map of execution ID → isShared boolean (from batch share status API) */
    shareStatusMap?: Record<string, boolean>
}

export function WorkflowHistoryList({ executions, isLoading, shareStatusMap = {} }: WorkflowHistoryListProps) {
    if (isLoading) {
        return (
            <div className="space-y-3">
                {Array.from({ length: 3 }).map((_, i) => (
                    <div key={i} className="h-16 rounded-lg bg-muted animate-pulse" />
                ))}
            </div>
        )
    }

    if (executions.length === 0) {
        return (
            <div className="text-center py-8">
                <EmptyStateIllustration variant="search" className="mb-3" />
                <p className="text-sm text-muted-foreground">
                    No reports yet. Run something in Studio to see results here.
                </p>
            </div>
        )
    }

    return (
        <div className="space-y-2">
            {executions.map(exec => (
                <Link
                    key={exec.id}
                    href={`/studio/history/${exec.id}`}
                    className="block p-4 rounded-lg border border-border hover:border-primary/50 transition-colors"
                >
                    <div className="flex items-center justify-between">
                        <div>
                            <h3 className="text-sm font-medium text-foreground">
                                {exec.workflowName.replace(/_/g, ' ')}
                            </h3>
                            <p className="text-xs text-muted-foreground mt-0.5">
                                {exec.vertical} &middot; {new Date(exec.createdAt).toLocaleDateString()}
                            </p>
                        </div>
                        <div className="flex items-center gap-3">
                            {exec.executionTimeMs && (
                                <span className="text-xs text-muted-foreground">
                                    {(exec.executionTimeMs / 1000).toFixed(1)}s
                                </span>
                            )}
                            <ReportStatusBadge status={exec.status} isShared={shareStatusMap[exec.id]} />
                        </div>
                    </div>
                </Link>
            ))}
        </div>
    )
}
