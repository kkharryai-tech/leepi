/**
 * Main workflow component — orchestrates landing, run, results, and tool views.
 *
 * Two-panel layout (sidebar | content), mirroring the chat page.
 * Canvas editor has been removed — all workflows go through RunPanel.
 */
'use client'

import { useCallback, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import {
    Sparkles,
    PanelLeftClose,
    PanelLeft,
} from 'lucide-react'
import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { useConnectorProvidersQuery } from '@/hooks/queries/use-connectors'
import { useSavedWorkflowsQuery } from '@/hooks/queries/use-workflows'
import { useDeleteSavedWorkflow } from '@/hooks/mutations/use-workflow-mutations'
import { workflowApi } from '@/lib/workflow-api'
import { BuilderLanding } from './builder-landing'
import { WorkflowSidebar } from './workflow-sidebar'
import { GenerateAndRunResults } from './generate-and-run-results'
import { RunPanel } from './run-panel'

import { AgentInputPanel } from './agent-input-panel'
import { cleanDisplayName } from './types'
import type { WorkflowDefinition } from './types'

export function WorkflowBuilder() {
    const {
        view,
        startRun,
        showSavedResults,
    } = useWorkflowBuilderStore()

    // Saved workflows — infinite query (auto-fetched by TanStack Query)
    const {
        data: savedWorkflowsData,
        isLoading: isLoadingSavedWorkflows,
        hasNextPage: hasMoreSavedWorkflows,
        fetchNextPage: fetchMoreSavedWorkflows,
    } = useSavedWorkflowsQuery()
    const savedWorkflows = savedWorkflowsData?.pages.flatMap(p => p.items || []) ?? []
    const savedWorkflowsTotal = savedWorkflowsData?.pages[0]?.total ?? 0

    const deleteSavedWorkflowMutation = useDeleteSavedWorkflow()

    // Connectors auto-fetched by TanStack Query (useConnectorProvidersQuery in BuilderLanding)
    useConnectorProvidersQuery()

    const [mobilePanel, setMobilePanel] = useState<'sidebar' | null>(null)
    const [sidebarCollapsed, setSidebarCollapsed] = useState(true)

    /** Clicking a saved workflow: show latest results if available, otherwise RunPanel. */
    const handleSelectWorkflow = useCallback(async (id: string) => {
        setMobilePanel(null)
        try {
            const [fullWf, latestExecRes] = await Promise.all([
                workflowApi.getCustomWorkflow(id),
                workflowApi.getLatestExecution(id),
            ])
            const displayName = cleanDisplayName(fullWf.name)

            if (latestExecRes.execution?.status === 'completed') {
                showSavedResults({
                    executionId: latestExecRes.execution.id,
                    customWorkflowId: id,
                    workflowName: fullWf.name,
                    prompt: latestExecRes.execution.inputQuery || displayName,
                    documentIds: latestExecRes.execution.documentIds || [],
                    resultData: latestExecRes.execution.checkpointState,
                    definition: fullWf.definition as WorkflowDefinition,
                    displayName,
                    description: fullWf.description || '',
                })
            } else {
                startRun({
                    prompt: `${displayName}: ${fullWf.description || 'Run workflow'}`,
                    displayName,
                    description: fullWf.description || '',
                    definition: fullWf.definition as WorkflowDefinition,
                })
            }
        } catch {
            // Silent fail — workflow may have been deleted
        }
    }, [startRun, showSavedResults])

    return (
        <div className="h-full flex overflow-hidden" data-testid="workflow-layout">
            {/* Desktop sidebar — collapsible on lg+ */}
            <div
                className={`hidden lg:flex shrink-0 border-r border-border overflow-hidden transition-[width] duration-200 ${
                    sidebarCollapsed ? 'w-0 border-r-0' : 'w-[280px]'
                }`}
            >
                <WorkflowSidebar
                    workflows={savedWorkflows}
                    isLoading={isLoadingSavedWorkflows}
                    onSelectWorkflow={handleSelectWorkflow}
                    onDeleteWorkflow={(id) => deleteSavedWorkflowMutation.mutate(id)}
                    hasMore={hasMoreSavedWorkflows}
                    onLoadMore={() => fetchMoreSavedWorkflows()}
                    totalCount={savedWorkflowsTotal}
                />
            </div>

            {/* Main content */}
            <div className="flex-1 flex flex-col min-w-0">
                {/* Desktop sidebar collapse toggle */}
                <div className="hidden lg:flex items-center px-3 py-1.5 shrink-0">
                    <button
                        onClick={() => setSidebarCollapsed((c) => !c)}
                        className="flex items-center gap-1.5 px-2 py-1.5 rounded-lg text-xs font-medium
                                   text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
                        data-testid="sidebar-collapse-toggle"
                        title={sidebarCollapsed ? 'Show sidebar' : 'Hide sidebar'}
                    >
                        {sidebarCollapsed ? <PanelLeft size={14} /> : <PanelLeftClose size={14} />}
                        {sidebarCollapsed && (
                            <span>
                                My Creations
                                {savedWorkflowsTotal > 0 && (
                                    <span className="ml-1 text-[10px] bg-muted px-1.5 py-0.5 rounded-full">
                                        {savedWorkflowsTotal}
                                    </span>
                                )}
                            </span>
                        )}
                    </button>
                </div>

                {/* Mobile sidebar toggle — visible below lg */}
                <div className="lg:hidden flex items-center px-3 py-1.5 sm:px-4 sm:py-2 border-b border-border bg-card shrink-0">
                    <button
                        onClick={() => setMobilePanel((p) => (p ? null : 'sidebar'))}
                        className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium
                                   text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
                        data-testid="mobile-sidebar-toggle"
                    >
                        <Sparkles size={14} />
                        My Creations
                        {savedWorkflowsTotal > 0 && (
                            <span className="ml-1 text-[10px] bg-muted px-1.5 py-0.5 rounded-full">
                                {savedWorkflowsTotal}
                            </span>
                        )}
                    </button>
                </div>

                {/* Mobile sidebar dropdown */}
                <AnimatePresence>
                    {mobilePanel === 'sidebar' && (
                        <motion.div
                            initial={{ height: 0, opacity: 0 }}
                            animate={{ height: 'auto', opacity: 1 }}
                            exit={{ height: 0, opacity: 0 }}
                            transition={{ duration: 0.2 }}
                            className="lg:hidden overflow-hidden border-b border-border"
                        >
                            <div className="max-h-[50vh] overflow-y-auto">
                                <WorkflowSidebar
                                    workflows={savedWorkflows}
                                    isLoading={isLoadingSavedWorkflows}
                                    onSelectWorkflow={handleSelectWorkflow}
                                    onDeleteWorkflow={(id) => deleteSavedWorkflowMutation.mutate(id)}
                                    hasMore={hasMoreSavedWorkflows}
                                    onLoadMore={() => fetchMoreSavedWorkflows()}
                                    totalCount={savedWorkflowsTotal}
                                />
                            </div>
                        </motion.div>
                    )}
                </AnimatePresence>

                {view === 'landing' && <BuilderLanding />}
                {view === 'run' && <RunPanel />}

                {view === 'results' && <GenerateAndRunResults />}
                {view === 'agent-input' && <AgentInputPanel />}
            </div>
        </div>
    )
}
