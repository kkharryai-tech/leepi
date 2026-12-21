/**
 * Workflow execution store — manages selection, execution, and polling state.
 *
 * Server state for listings (verticals, quota, history, saved workflows) has been
 * migrated to TanStack Query hooks in hooks/queries/use-workflows.ts.
 * This store retains only client-side execution state with complex side effects
 * (exponential backoff polling, 429 differentiation, progress tracking).
 */

import { create } from 'zustand'
import { toast } from 'sonner'
import {
    workflowApi,
    type WorkflowInfo,
    type WorkflowResultResponse,
} from '@/lib/workflow-api'
import { getErrorMessage, isTierLimitError, getTierLimitInfo, getTierDisplayName } from '@/lib/error-utils'

// Exponential backoff polling delays (ms) — fast at start, slows down
const POLL_DELAYS = [1000, 1000, 2000, 2000, 3000, 5000]
const MAX_POLL_ATTEMPTS = 120 // ~8 min max with escalating delays

interface WorkflowState {
    // Selection
    selectedWorkflow: WorkflowInfo | null
    selectedVertical: string | null

    // Execution
    isExecuting: boolean
    executionId: string | null
    currentStep: number
    stepsTotal: number
    stepNames: string[]
    result: WorkflowResultResponse | null
    error: string | null
}

interface WorkflowActions {
    selectWorkflow: (workflow: WorkflowInfo, vertical: string) => void
    clearSelection: () => void
    executeWorkflow: (query: string, documentIds: string[]) => Promise<void>
    cancelExecution: () => Promise<void>
    pollExecution: (executionId: string) => Promise<void>
}

export const useWorkflowStore = create<WorkflowState & WorkflowActions>((set, get) => ({
    // --- State ---
    selectedWorkflow: null,
    selectedVertical: null,
    isExecuting: false,
    executionId: null,
    currentStep: 0,
    stepsTotal: 0,
    stepNames: [],
    result: null,
    error: null,

    // --- Actions ---
    selectWorkflow: (workflow: WorkflowInfo, vertical: string) => {
        set({
            selectedWorkflow: workflow,
            selectedVertical: vertical,
            stepNames: workflow.stepNames || [],
            result: null,
            error: null,
            currentStep: 0,
            stepsTotal: 0,
        })
    },

    clearSelection: () => {
        set({
            selectedWorkflow: null,
            selectedVertical: null,
            isExecuting: false,
            executionId: null,
            stepNames: [],
            result: null,
            error: null,
            currentStep: 0,
            stepsTotal: 0,
        })
    },

    executeWorkflow: async (query: string, documentIds: string[]) => {
        const { selectedWorkflow } = get()
        if (!selectedWorkflow) return

        set({ isExecuting: true, error: null, result: null, currentStep: 0 })
        try {
            const response = await workflowApi.executeWorkflow({
                workflowName: selectedWorkflow.name,
                query,
                documentIds,
            })
            set({ executionId: response.executionId })
            // Start polling for progress
            await get().pollExecution(response.executionId)
        } catch (error: any) {
            if (isTierLimitError(error)) {
                const info = getTierLimitInfo(error)
                set({ isExecuting: false, error: null })
                toast.error('Plan upgrade required', {
                    description: info.message,
                    action: {
                        label: `Upgrade to ${getTierDisplayName(info.requiredTier)}`,
                        onClick: () => { window.location.href = '/settings?tab=usage' },
                    },
                    duration: 8000,
                })
            } else {
                const msg = getErrorMessage(error, 'Workflow execution failed')
                set({ isExecuting: false, error: msg })
                toast.error(msg)
            }
        }
    },

    cancelExecution: async () => {
        const { executionId } = get()
        if (!executionId) return
        try {
            await workflowApi.cancelExecution(executionId)
            set({ isExecuting: false, error: 'Workflow cancelled' })
            toast.info('Workflow cancelled')
        } catch (error: any) {
            toast.error(getErrorMessage(error, 'Failed to cancel workflow'))
        }
    },

    pollExecution: async (executionId: string) => {
        let attempt = 0
        while (attempt < MAX_POLL_ATTEMPTS) {
            try {
                const execution = await workflowApi.getExecution(executionId)

                if (execution.status === 'completed') {
                    // Extract structured sections from generator step (SmartCardRenderer)
                    const generatorStep = Object.values(execution.checkpointState || {})
                        .find((step: any) => step?.structured_sections)
                    const structuredSections = (generatorStep as any)?.structured_sections || null

                    set({
                        isExecuting: false,
                        currentStep: execution.stepsCompleted,
                        stepsTotal: execution.stepsTotal,
                        result: {
                            status: 'completed',
                            result: execution.checkpointState ? { content: JSON.stringify(execution.checkpointState) } : null,
                            structuredData: execution.checkpointState,
                            structuredSections,
                            stepsCompleted: execution.stepsCompleted,
                            executionTimeMs: execution.executionTimeMs || 0,
                            format: structuredSections ? 'structured_json' : undefined,
                        },
                    })
                    return
                }

                if (execution.status === 'failed' || execution.status === 'cancelled') {
                    set({
                        isExecuting: false,
                        currentStep: execution.stepsCompleted,
                        stepsTotal: execution.stepsTotal,
                        error: execution.errorMessage || `Workflow ${execution.status}`,
                    })
                    return
                }

                // Update progress
                set({
                    currentStep: execution.stepsCompleted,
                    stepsTotal: execution.stepsTotal,
                })
            } catch {
                // Network error — keep polling
            }

            const delay = POLL_DELAYS[Math.min(attempt, POLL_DELAYS.length - 1)]
            await new Promise(r => setTimeout(r, delay))
            attempt++
        }

        // Exceeded max attempts
        set({
            isExecuting: false,
            error: 'Workflow execution timed out. Check history for results.',
        })
    },
}))
