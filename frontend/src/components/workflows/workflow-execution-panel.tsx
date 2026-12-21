'use client'

import type { WorkflowInfo, WorkflowResultResponse } from '@/lib/workflow-api'
import { WorkflowInputForm } from './workflow-input-form'
import { WorkflowProgressSteps } from './workflow-progress-steps'
import { WorkflowResultCard } from './workflow-result-card'
import { WorkflowQuotaBadge } from './workflow-quota-badge'
import { WorkflowActiveIndicator } from './workflow-active-indicator'

interface WorkflowExecutionPanelProps {
    workflow: WorkflowInfo
    vertical: string
    isExecuting: boolean
    currentStep: number
    stepsTotal: number
    stepNames?: string[]
    result: WorkflowResultResponse | null
    error: string | null
    quotaRemaining: number
    quotaLimit: number
    onExecute: (query: string, documentIds: string[]) => void
    onCancel?: () => void
    onBack: () => void
    documents?: { id: string; title: string }[]
}

export function WorkflowExecutionPanel({
    workflow,
    vertical,
    isExecuting,
    currentStep,
    stepsTotal,
    stepNames,
    result,
    error,
    quotaRemaining,
    quotaLimit,
    onExecute,
    onCancel,
    onBack,
    documents,
}: WorkflowExecutionPanelProps) {
    return (
        <div className="space-y-6">
            {/* Header */}
            <div className="flex items-center justify-between">
                <div>
                    <button
                        onClick={onBack}
                        className="text-sm text-muted-foreground hover:text-foreground mb-1"
                    >
                        &larr; Back to Studio
                    </button>
                    <h2 className="text-lg font-semibold text-foreground">
                        {workflow.name.replace(/_/g, ' ')}
                    </h2>
                    <p className="text-sm text-muted-foreground">
                        {workflow.description}
                    </p>
                </div>
                <div className="flex flex-col items-end gap-1">
                    <WorkflowQuotaBadge remaining={quotaRemaining} limit={quotaLimit} />
                    <WorkflowActiveIndicator isExecuting={isExecuting} quotaLimit={quotaLimit} />
                </div>
            </div>

            {/* Proactive quota exhaustion guard */}
            {quotaRemaining <= 0 && quotaLimit !== -1 && (
                <div className="p-4 rounded-lg bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800" role="alert" aria-label="quota exhausted">
                    <p className="text-sm text-amber-700 dark:text-amber-300 font-medium">
                        Monthly quota exhausted
                    </p>
                    <p className="text-xs text-amber-600 dark:text-amber-400 mt-1">
                        You have used all {quotaLimit} workflow reports this month.
                    </p>
                    <a
                        href="/settings"
                        className="mt-2 inline-block text-xs font-medium text-primary hover:text-primary/80"
                    >
                        Upgrade your plan &rarr;
                    </a>
                </div>
            )}

            {/* Input form — disabled when executing or quota exhausted */}
            <WorkflowInputForm
                onSubmit={onExecute}
                disabled={isExecuting || (quotaRemaining <= 0 && quotaLimit !== -1)}
                documents={documents}
            />

            {/* Progress + Cancel */}
            {isExecuting && stepsTotal > 0 && (
                <div className="space-y-3">
                    <WorkflowProgressSteps
                        currentStep={currentStep}
                        stepsTotal={stepsTotal}
                        stepNames={stepNames}
                    />
                    {onCancel && (
                        <button
                            onClick={onCancel}
                            className="px-3 py-1.5 text-xs font-medium text-red-600 border border-red-300 rounded-md hover:bg-red-50 dark:text-red-400 dark:border-red-700 dark:hover:bg-red-900/20 transition-colors"
                        >
                            Cancel
                        </button>
                    )}
                </div>
            )}

            {/* Error */}
            {error && (
                <div className="p-4 rounded-lg bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800" role="alert">
                    <p className="text-sm text-red-700 dark:text-red-300">{error}</p>
                </div>
            )}

            {/* Result */}
            {result && <WorkflowResultCard result={result} />}
        </div>
    )
}
