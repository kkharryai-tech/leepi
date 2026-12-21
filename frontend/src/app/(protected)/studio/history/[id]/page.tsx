'use client'

import { useEffect, useState } from 'react'
import { useParams } from 'next/navigation'
import Link from 'next/link'
import { workflowApi, type WorkflowExecution } from '@/lib/workflow-api'
import { WorkflowHistoryDetail } from '@/components/workflows/workflow-history-detail'

export default function WorkflowExecutionDetailPage() {
    const params = useParams<{ id: string }>()
    const [execution, setExecution] = useState<WorkflowExecution | null>(null)
    const [isLoading, setIsLoading] = useState(true)
    const [error, setError] = useState<string | null>(null)

    useEffect(() => {
        if (!params.id) return

        const load = async () => {
            try {
                const data = await workflowApi.getExecution(params.id)
                setExecution(data)
            } catch {
                setError('Failed to load execution details')
            } finally {
                setIsLoading(false)
            }
        }
        load()
    }, [params.id])

    return (
        <div className="max-w-7xl mx-auto px-4 py-6 md:px-6 md:py-8">
            <Link
                href="/studio/history"
                className="text-sm text-muted-foreground hover:text-foreground mb-4 inline-block"
            >
                &larr; Back to History
            </Link>

            {isLoading && (
                <div className="h-48 rounded-lg bg-muted animate-pulse" />
            )}

            {error && (
                <div className="p-4 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800" role="alert">
                    <p className="text-sm text-red-700 dark:text-red-300">{error}</p>
                </div>
            )}

            {execution && <WorkflowHistoryDetail execution={execution} />}
        </div>
    )
}
