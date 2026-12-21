'use client'

import { useCallback } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { toast } from 'sonner'
import { workflowApi, type WorkflowResultResponse } from '@/lib/workflow-api'
import { SmartCardRenderer } from './smart-card-renderer'

interface WorkflowResultCardProps {
    result: WorkflowResultResponse
    /** Execution ID — enables CRUD editing when provided. */
    executionId?: string | null
}

function downloadAsJson(data: Record<string, any>) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `workflow-result-${Date.now()}.json`
    a.click()
    URL.revokeObjectURL(url)
}

function downloadAsText(content: string) {
    const blob = new Blob([content], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `workflow-result-${Date.now()}.txt`
    a.click()
    URL.revokeObjectURL(url)
}

/** Render checkpoint_state as step-by-step cards */
function StepResultCards({ data }: { data: Record<string, any> }) {
    const entries = Object.entries(data)
    if (entries.length === 0) return null

    return (
        <div className="space-y-4">
            {entries.map(([stepName, stepData], i) => (
                <div key={stepName} className="border border-border rounded-lg overflow-hidden">
                    <div className="px-4 py-2 bg-muted border-b border-border">
                        <h4 className="text-sm font-medium text-foreground">
                            Step {i + 1}: {stepName.replace(/_/g, ' ')}
                        </h4>
                    </div>
                    <div className="p-4">
                        {typeof stepData === 'string' ? (
                            <div className="prose prose-sm dark:prose-invert max-w-none">
                                <ReactMarkdown remarkPlugins={[remarkGfm]}>{stepData}</ReactMarkdown>
                            </div>
                        ) : typeof stepData === 'object' && stepData !== null ? (
                            <div className="space-y-2">
                                {Object.entries(stepData).map(([key, val]) => (
                                    <div key={key}>
                                        <span className="text-xs font-medium text-muted-foreground">
                                            {key.replace(/_/g, ' ')}:
                                        </span>
                                        <div className="prose prose-sm dark:prose-invert max-w-none mt-0.5">
                                            <ReactMarkdown remarkPlugins={[remarkGfm]}>
                                                {typeof val === 'string' ? val : JSON.stringify(val, null, 2)}
                                            </ReactMarkdown>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        ) : (
                            <p className="text-sm text-foreground">{String(stepData)}</p>
                        )}
                    </div>
                </div>
            ))}
        </div>
    )
}

export function WorkflowResultCard({ result, executionId }: WorkflowResultCardProps) {
    const format = result.format || 'markdown'
    const isPartial = result.status === 'failed' && result.partialResults && result.partialResults.length > 0

    const handleDownloadJson = useCallback(() => {
        if (result.structuredData) downloadAsJson(result.structuredData)
    }, [result.structuredData])

    const handleDownloadText = useCallback(() => {
        if (result.result?.content) downloadAsText(result.result.content)
    }, [result.result?.content])

    // SmartCardRenderer: structured JSON sections from Generator (highest priority)
    const hasStructuredSections = result.structuredSections
        && Array.isArray(result.structuredSections)
        && result.structuredSections.length > 0

    // Legacy: find final generator output from checkpoint_state
    // Only show the last step's content, not all intermediate steps
    const generatorContent = !hasStructuredSections && result.structuredData
        ? (() => {
            const entries = Object.entries(result.structuredData)
            for (let i = entries.length - 1; i >= 0; i--) {
                const val = entries[i][1] as any
                if (val && typeof val === 'object' && 'content' in val && typeof val.content === 'string') {
                    return val.content
                }
            }
            return null
        })()
        : null

    const hasStructuredSteps = !hasStructuredSections
        && result.structuredData && typeof result.structuredData === 'object'
        && Object.keys(result.structuredData).length > 0

    return (
        <div className="rounded-lg border border-border overflow-hidden">
            {/* Partial results warning */}
            {isPartial && (
                <div className="px-4 py-2 bg-yellow-50 dark:bg-yellow-900/20 border-b border-yellow-200 dark:border-yellow-800" role="alert">
                    <p className="text-sm text-yellow-700 dark:text-yellow-300">
                        Workflow completed {result.stepsCompleted} steps before failing. Partial results shown below.
                    </p>
                </div>
            )}

            {/* Content */}
            <div className="p-4">
                {/* Top priority: SmartCardRenderer for structured JSON sections — interactive when executionId present */}
                {hasStructuredSections && (
                    <SmartCardRenderer
                        sections={result.structuredSections!}
                        onSectionUpdate={executionId ? (sectionId, data) => {
                            workflowApi.updateSection(executionId, sectionId, data).catch((err) => {
                                const detail = err?.response?.data?.detail || 'Your edits were not saved.'
                                toast.error('Failed to save changes', { description: detail })
                            })
                        } : undefined}
                    />
                )}

                {/* Show only the final generator output (not all intermediate steps) */}
                {!hasStructuredSections && generatorContent && format !== 'checklist' && (
                    <div className="prose prose-sm dark:prose-invert max-w-none" data-testid="markdown-content">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>{generatorContent}</ReactMarkdown>
                    </div>
                )}

                {/* Fallback: markdown content from result.content */}
                {!hasStructuredSections && !generatorContent && result.result?.content && (
                    <div className="prose prose-sm dark:prose-invert max-w-none" data-testid="markdown-content">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.result.content}</ReactMarkdown>
                    </div>
                )}

                {format === 'checklist' && result.checklistResults && (
                    <div data-testid="checklist-content" className="space-y-2">
                        {result.checklistResults.map((item, i) => (
                            <div key={i} className="flex items-center gap-2 text-sm">
                                <span className={item.passed ? 'text-green-500' : 'text-red-500'}>
                                    {item.passed ? '✓' : '✗'}
                                </span>
                                <span className={item.passed ? 'text-foreground' : 'text-red-700 dark:text-red-300'}>
                                    {item.label}
                                </span>
                            </div>
                        ))}
                    </div>
                )}
            </div>

            {/* Footer: metadata + download buttons */}
            <div className="px-4 py-2 bg-muted border-t border-border flex items-center justify-between">
                <span className="text-xs text-muted-foreground">
                    {result.stepsCompleted} steps completed
                    {result.executionTimeMs > 0 && ` · ${(result.executionTimeMs / 1000).toFixed(1)}s`}
                </span>
                <div className="flex gap-2">
                    {hasStructuredSteps && (
                        <button
                            onClick={handleDownloadJson}
                            className="text-xs text-primary hover:text-primary/80"
                        >
                            Download JSON
                        </button>
                    )}
                    {result.result?.content && (
                        <button
                            onClick={handleDownloadText}
                            className="text-xs text-primary hover:text-primary/80"
                        >
                            Download TXT
                        </button>
                    )}
                </div>
            </div>
        </div>
    )
}
