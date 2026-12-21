'use client'

import Link from 'next/link'
import { useWorkflowExecutionsQuery } from '@/hooks/queries/use-workflows'
import { WorkflowHistoryList } from '@/components/workflows/workflow-history-list'

export default function WorkflowHistoryPage() {
    const { data, isLoading } = useWorkflowExecutionsQuery()

    return (
        <div className="max-w-7xl mx-auto px-4 py-6 md:px-6 md:py-8">
            <div className="flex items-center justify-between mb-6">
                <div>
                    <h1 className="text-2xl font-bold text-foreground">
                        Recent Reports
                    </h1>
                    <p className="mt-1 text-sm text-muted-foreground">
                        View your past reports.
                    </p>
                </div>
                <Link
                    href="/studio"
                    className="text-sm text-primary hover:text-primary/80"
                >
                    &larr; Back to Studio
                </Link>
            </div>
            <WorkflowHistoryList executions={data?.items || []} isLoading={isLoading} />
        </div>
    )
}
