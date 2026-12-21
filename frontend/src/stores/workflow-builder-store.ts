/**
 * Zustand store for the workflow system.
 *
 * Manages view state, run config, and generate-and-run flow.
 * Canvas editor has been removed — all workflows go through RunPanel.
 */
'use client'

import { create } from 'zustand'
import { toast } from 'sonner'
import { getQueryClient } from '@/lib/query-client'
import { queryKeys } from '@/lib/query-keys'
import { isTierLimitError, getTierLimitInfo, getTierDisplayName } from '@/lib/error-utils'
import { trackEvent } from '@/lib/analytics'
import type { WorkflowDefinition } from '@/components/workflows/builder/types'
import type { AgentSource, AgentInfo } from '@/lib/agent-api'

/** State for generate-and-run inline results view. */
export interface GenerateAndRunState {
    phase: 'idle' | 'generating' | 'running' | 'done' | 'error'
    prompt: string
    documentIds: string[]
    definition: Record<string, any> | null
    reasoning: string
    executionId: string | null
    customWorkflowId: string | null
    workflowName: string | null
    progress: { current: number; total: number }
    resultData: Record<string, any> | null
    errorMsg: string
}

const INITIAL_GENERATE_AND_RUN: GenerateAndRunState = {
    phase: 'idle',
    prompt: '',
    documentIds: [],
    definition: null,
    reasoning: '',
    executionId: null,
    customWorkflowId: null,
    workflowName: null,
    progress: { current: 0, total: 0 },
    resultData: null,
    errorMsg: '',
}

/** Config for the inline run panel — set when user clicks a workflow card. */
export interface RunConfig {
    /** Curated prompt (hidden from user) — drives the intelligence pipeline. */
    prompt: string
    displayName: string
    description: string
    /** Optional workflow definition (stored for reference, not used in run path). */
    definition?: WorkflowDefinition
    /** Pre-selected document IDs (e.g. carried from chat via suggestion pill). */
    documentIds?: string[]
}

/** Params for showing saved workflow results without re-executing. */
export interface ShowSavedResultsParams {
    executionId: string
    customWorkflowId: string
    workflowName: string
    prompt: string
    documentIds: string[]
    resultData: Record<string, any> | null
    definition?: WorkflowDefinition
    displayName: string
    description: string
}

/** State for agent run (synchronous — no polling needed). */
export interface AgentRunState {
    phase: 'idle' | 'running' | 'done' | 'error'
    executionId: string | null
    sections: Record<string, any>[]
    metadata: Record<string, any>
    errorMsg: string
}

const INITIAL_AGENT_RUN: AgentRunState = {
    phase: 'idle',
    executionId: null,
    sections: [],
    metadata: {},
    errorMsg: '',
}

interface WorkflowBuilderState {
    view: 'landing' | 'results' | 'run' | 'agent-input'
    generateAndRunState: GenerateAndRunState
    runConfig: RunConfig | null

    /** Agent view state */
    activeAgent: AgentInfo | null
    agentSources: AgentSource[]
    agentPrompt: string
    agentOptions: Record<string, any>
    agentRunState: AgentRunState

    setView: (view: 'landing' | 'results' | 'run' | 'agent-input') => void
    startRun: (config: RunConfig) => void
    showSavedResults: (params: ShowSavedResultsParams) => void
    generateAndRun: (prompt: string, documentIds: string[]) => Promise<void>
    runAgain: () => void
    backToLanding: () => void
    reset: () => void

    /** Agent actions */
    startAgent: (agent: AgentInfo) => void
    addAgentSource: (source: AgentSource) => void
    removeAgentSource: (index: number) => void
    setAgentPrompt: (text: string) => void
    setAgentOption: (key: string, value: any) => void
    runAgent: (slug: string) => Promise<void>
}

export const useWorkflowBuilderStore = create<WorkflowBuilderState>((set, get) => ({
    view: 'landing',
    generateAndRunState: { ...INITIAL_GENERATE_AND_RUN },
    runConfig: null,

    activeAgent: null,
    agentSources: [],
    agentPrompt: '',
    agentOptions: {},
    agentRunState: { ...INITIAL_AGENT_RUN },

    setView: (view) => set({ view }),

    startRun: (config) => set({ view: 'run', runConfig: config }),

    showSavedResults: (params) => set({
        view: 'results',
        runConfig: {
            prompt: params.prompt,
            displayName: params.displayName,
            description: params.description,
            definition: params.definition,
        },
        generateAndRunState: {
            ...INITIAL_GENERATE_AND_RUN,
            phase: 'done',
            prompt: params.prompt,
            documentIds: params.documentIds,
            executionId: params.executionId,
            customWorkflowId: params.customWorkflowId,
            workflowName: params.workflowName,
            resultData: params.resultData,
        },
    }),

    generateAndRun: async (prompt: string, documentIds: string[]) => {
        trackEvent('workflow_started', { promptLength: prompt.length, documentCount: documentIds.length })
        set({
            view: 'results',
            generateAndRunState: {
                ...INITIAL_GENERATE_AND_RUN,
                phase: 'generating',
                prompt,
                documentIds,
            },
        })

        try {
            const { workflowApi } = await import('@/lib/workflow-api')

            // Step 1: Generate + save + start execution
            const response = await workflowApi.generateAndRun({
                prompt,
                documentIds,
            })

            set({
                generateAndRunState: {
                    ...get().generateAndRunState,
                    phase: 'running',
                    definition: response.definition,
                    reasoning: response.reasoning,
                    executionId: response.executionId,
                    customWorkflowId: response.customWorkflowId,
                    workflowName: response.workflowName,
                },
            })

            // Step 2: Poll for completion
            const POLL_DELAYS = [1000, 1000, 2000, 2000, 3000, 5000]
            let attempt = 0
            const MAX_ATTEMPTS = 120

            while (attempt < MAX_ATTEMPTS) {
                const execution = await workflowApi.getExecution(response.executionId)
                set({
                    generateAndRunState: {
                        ...get().generateAndRunState,
                        progress: { current: execution.stepsCompleted, total: execution.stepsTotal },
                    },
                })

                if (execution.status === 'completed') {
                    set({
                        generateAndRunState: {
                            ...get().generateAndRunState,
                            phase: 'done',
                            resultData: execution.checkpointState,
                        },
                    })
                    trackEvent('workflow_completed', { workflowName: response.workflowName })
                    // Invalidate saved workflows (new workflow auto-saved) and quota
                    const qc = getQueryClient()
                    qc.invalidateQueries({ queryKey: queryKeys.workflows.custom() })
                    qc.invalidateQueries({ queryKey: queryKeys.workflows.quota() })
                    return
                }

                if (execution.status === 'failed' || execution.status === 'cancelled') {
                    set({
                        generateAndRunState: {
                            ...get().generateAndRunState,
                            phase: 'error',
                            errorMsg: execution.errorMessage || `Workflow ${execution.status}`,
                        },
                    })
                    return
                }

                const delay = POLL_DELAYS[Math.min(attempt, POLL_DELAYS.length - 1)]
                await new Promise((r) => setTimeout(r, delay))
                attempt++
            }

            // Timeout
            set({
                generateAndRunState: {
                    ...get().generateAndRunState,
                    phase: 'error',
                    errorMsg: 'Workflow timed out',
                },
            })
        } catch (err: any) {
            if (isTierLimitError(err)) {
                const info = getTierLimitInfo(err)
                toast.error('Plan upgrade required', {
                    description: info.message,
                    action: {
                        label: `Upgrade to ${getTierDisplayName(info.requiredTier)}`,
                        onClick: () => { window.location.href = '/settings?tab=usage' },
                    },
                    duration: 8000,
                })
                set({
                    generateAndRunState: {
                        ...get().generateAndRunState,
                        phase: 'error',
                        errorMsg: info.message,
                    },
                })
            } else {
                const detail = err?.response?.data?.detail
                const msg = typeof detail === 'string' ? detail : err?.message || 'Failed to generate and run workflow'
                set({
                    generateAndRunState: {
                        ...get().generateAndRunState,
                        phase: 'error',
                        errorMsg: msg,
                    },
                })
            }
        }
    },

    runAgain: () => {
        const { generateAndRunState, runConfig } = get()
        set({
            view: 'run',
            runConfig: runConfig || {
                prompt: generateAndRunState.prompt,
                displayName: generateAndRunState.workflowName || 'Workflow',
                description: '',
            },
        })
    },

    backToLanding: () => {
        set({
            view: 'landing',
            generateAndRunState: { ...INITIAL_GENERATE_AND_RUN },
            runConfig: null,
            agentRunState: { ...INITIAL_AGENT_RUN },
        })
    },

    reset: () => {
        set({
            view: 'landing',
            generateAndRunState: { ...INITIAL_GENERATE_AND_RUN },
            runConfig: null,
            activeAgent: null,
            agentSources: [],
            agentPrompt: '',
            agentOptions: {},
            agentRunState: { ...INITIAL_AGENT_RUN },
        })
    },

    startAgent: (agent) => {
        // Pre-fill defaults from agent's inputFields
        const defaults: Record<string, any> = {}
        for (const field of agent.inputFields ?? []) {
            if (field.default !== null && field.default !== undefined) {
                defaults[field.key] = field.default
            }
        }
        set({
            view: 'agent-input',
            activeAgent: agent,
            agentSources: [],
            agentPrompt: '',
            agentOptions: defaults,
            agentRunState: { ...INITIAL_AGENT_RUN },
        })
    },

    addAgentSource: (source) => {
        set((state) => ({ agentSources: [...state.agentSources, source] }))
    },

    removeAgentSource: (index) => {
        set((state) => ({
            agentSources: state.agentSources.filter((_, i) => i !== index),
        }))
    },

    setAgentPrompt: (text) => set({ agentPrompt: text }),

    setAgentOption: (key, value) => {
        set((state) => ({ agentOptions: { ...state.agentOptions, [key]: value } }))
    },

    runAgent: async (slug) => {
        const { agentSources, agentPrompt, agentOptions } = get()
        set({ agentRunState: { ...INITIAL_AGENT_RUN, phase: 'running' } })
        try {
            const { agentApi } = await import('@/lib/agent-api')
            const { workflowApi } = await import('@/lib/workflow-api')

            // Fire — returns 202 with executionId (agent runs in background)
            const result = await agentApi.run(slug, agentSources, agentPrompt, agentOptions)
            const executionId = result.executionId

            // Backward compat: if old backend returned sections directly, use them
            if (result.sections && result.sections.length > 0) {
                set({
                    agentRunState: {
                        phase: 'done',
                        executionId,
                        sections: result.sections,
                        metadata: result.metadata || {},
                        errorMsg: '',
                    },
                })
                trackEvent('agent_run_completed', { slug, sectionCount: result.sections.length })
                return
            }

            // Poll GET /workflows/executions/{id} for completion
            const POLL_DELAYS = [1000, 1000, 2000, 2000, 3000, 5000]
            const MAX_ATTEMPTS = 120
            let attempt = 0

            while (attempt < MAX_ATTEMPTS) {
                const execution = await workflowApi.getExecution(executionId)

                if (execution.status === 'completed') {
                    const sd = execution.structuredData ?? {}
                    const sections = sd.sections ?? []
                    const metadata = sd.metadata ?? {}
                    set({
                        agentRunState: {
                            phase: 'done',
                            executionId,
                            sections,
                            metadata,
                            errorMsg: '',
                        },
                    })
                    trackEvent('agent_run_completed', { slug, sectionCount: sections.length })
                    return
                }

                if (execution.status === 'failed' || execution.status === 'cancelled') {
                    set({
                        agentRunState: {
                            ...INITIAL_AGENT_RUN,
                            phase: 'error',
                            errorMsg: execution.errorMessage || `Agent ${execution.status}`,
                        },
                    })
                    return
                }

                // Still pending/running — wait and retry with exponential backoff
                const delay = POLL_DELAYS[Math.min(attempt, POLL_DELAYS.length - 1)]
                await new Promise((r) => setTimeout(r, delay))
                attempt++
            }

            // Exceeded max polling attempts (~8 min)
            set({
                agentRunState: {
                    ...INITIAL_AGENT_RUN,
                    phase: 'error',
                    errorMsg: 'Agent run timed out. Check your results in Studio history.',
                },
            })
        } catch (err: any) {
            const detail = err?.response?.data?.detail
            const msg = typeof detail === 'string' ? detail : err?.message || 'Agent run failed'
            set({
                agentRunState: {
                    ...INITIAL_AGENT_RUN,
                    phase: 'error',
                    errorMsg: msg,
                },
            })
        }
    },
}))
