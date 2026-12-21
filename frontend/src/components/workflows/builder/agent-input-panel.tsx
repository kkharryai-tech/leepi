'use client'

/**
 * AgentInputPanel — two-part agent UI.
 *
 * Top half:  SourcePicker + prompt textarea + dynamic options form
 * Bottom half: results via SmartCardRenderer once the agent run is done
 */

import { ArrowLeft, Loader2, AlertCircle } from 'lucide-react'
import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { SourcePicker } from './source-picker'
import { SmartCardRenderer } from '../smart-card-renderer'
import type { OutputSection } from '@/lib/workflow-api'

export function AgentInputPanel() {
    const {
        activeAgent,
        agentSources,
        agentPrompt,
        agentOptions,
        agentRunState,
        addAgentSource,
        removeAgentSource,
        setAgentPrompt,
        setAgentOption,
        runAgent,
        backToLanding,
    } = useWorkflowBuilderStore()

    if (!activeAgent) return null

    const isRunning = agentRunState.phase === 'running'
    const isDone = agentRunState.phase === 'done'
    const isError = agentRunState.phase === 'error'
    const hasValidInput = agentSources.length > 0

    const handleRun = () => {
        if (!hasValidInput || isRunning) return
        runAgent(activeAgent.slug)
    }

    return (
        <div className="flex-1 overflow-y-auto flex flex-col bg-muted/30">
            <div className="w-full max-w-2xl mx-auto px-4 py-6 space-y-5">
                {/* Back + header */}
                <div className="flex items-center gap-3">
                    <button
                        onClick={backToLanding}
                        className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors"
                    >
                        <ArrowLeft size={13} />
                        Back
                    </button>
                    <div className="h-4 w-px bg-border" />
                    <div>
                        <h2 className="text-sm font-semibold text-foreground">{activeAgent.displayName ?? 'Agent'}</h2>
                        <p className="text-xs text-muted-foreground">{activeAgent.description ?? ''}</p>
                    </div>
                </div>

                {/* Sources */}
                <div className="space-y-2">
                    <label className="text-xs font-medium text-foreground">Sources</label>
                    <SourcePicker
                        sources={agentSources}
                        acceptedSources={activeAgent.acceptedSources ?? []}
                        maxSources={activeAgent.maxSources ?? 10}
                        onAdd={addAgentSource}
                        onRemove={removeAgentSource}
                    />
                </div>

                {/* Prompt */}
                <div className="space-y-2">
                    <label className="text-xs font-medium text-foreground">
                        Your instructions{' '}
                        <span className="text-muted-foreground font-normal">(optional)</span>
                    </label>
                    <textarea
                        value={agentPrompt}
                        onChange={(e) => setAgentPrompt(e.target.value)}
                        placeholder="Describe what you want… (e.g. Focus on ROI data, create 12 slides, target executives)"
                        rows={3}
                        className="w-full text-xs px-3 py-2 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary resize-none"
                    />
                </div>

                {/* Dynamic options */}
                {(activeAgent.inputFields ?? []).length > 0 && (
                    <div className="space-y-3">
                        <label className="text-xs font-medium text-foreground">Options</label>
                        <div className="grid grid-cols-2 gap-3">
                            {(activeAgent.inputFields ?? []).map((field) => (
                                <div key={field.key} className="space-y-1">
                                    <label className="text-xs text-muted-foreground">{field.label}</label>
                                    {field.type === 'select' && (
                                        <select
                                            value={agentOptions[field.key] ?? field.default ?? ''}
                                            onChange={(e) => setAgentOption(field.key, e.target.value)}
                                            className="w-full text-xs px-2 py-1.5 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
                                        >
                                            {(field.options ?? []).map((opt) => (
                                                <option key={opt} value={opt}>{opt}</option>
                                            ))}
                                        </select>
                                    )}
                                    {field.type === 'number' && (
                                        <input
                                            type="number"
                                            value={agentOptions[field.key] ?? field.default ?? ''}
                                            onChange={(e) => setAgentOption(field.key, Number(e.target.value))}
                                            placeholder={field.placeholder}
                                            className="w-full text-xs px-2 py-1.5 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
                                        />
                                    )}
                                    {field.type === 'text' && (
                                        <input
                                            type="text"
                                            value={agentOptions[field.key] ?? field.default ?? ''}
                                            onChange={(e) => setAgentOption(field.key, e.target.value)}
                                            placeholder={field.placeholder}
                                            className="w-full text-xs px-2 py-1.5 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
                                        />
                                    )}
                                    {field.type === 'textarea' && (
                                        <textarea
                                            value={agentOptions[field.key] ?? field.default ?? ''}
                                            onChange={(e) => setAgentOption(field.key, e.target.value)}
                                            placeholder={field.placeholder}
                                            rows={2}
                                            className="w-full text-xs px-2 py-1.5 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary resize-none"
                                        />
                                    )}
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                {/* Run button */}
                <button
                    onClick={handleRun}
                    disabled={!hasValidInput || isRunning}
                    className="w-full flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-primary text-white text-sm font-semibold disabled:opacity-40 transition-opacity"
                >
                    {isRunning ? (
                        <>
                            <Loader2 size={14} className="animate-spin" />
                            Running…
                        </>
                    ) : (
                        `Generate ${activeAgent.displayName ?? 'Presentation'}`
                    )}
                </button>

                {!hasValidInput && !isRunning && (
                    <p className="text-xs text-center text-muted-foreground">
                        Add at least one source to continue.
                    </p>
                )}

                {/* Error */}
                {isError && (
                    <div className="flex items-start gap-2 p-3 rounded-lg bg-destructive/10 text-destructive text-xs">
                        <AlertCircle size={13} className="mt-0.5 shrink-0" />
                        <span>{agentRunState.errorMsg}</span>
                    </div>
                )}

                {/* Results */}
                {isDone && agentRunState.sections.length > 0 && (
                    <div className="pt-2 border-t border-border">
                        <div className="flex items-center justify-between mb-3">
                            <p className="text-xs font-medium text-foreground">Results</p>
                            <button
                                onClick={handleRun}
                                className="text-xs text-muted-foreground hover:text-foreground transition-colors"
                            >
                                Re-run
                            </button>
                        </div>
                        <SmartCardRenderer
                            sections={agentRunState.sections as OutputSection[]}
                            title={activeAgent.displayName ?? 'Presentation'}
                        />
                    </div>
                )}
            </div>
        </div>
    )
}
