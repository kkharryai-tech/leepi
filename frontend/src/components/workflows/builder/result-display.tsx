/**
 * ResultDisplay — Renders workflow execution results using SmartCardRenderer
 * for structured sections, with fallbacks for plain text and per-step summaries.
 *
 * Extracted from builder-landing.tsx for reuse across generate-and-run-results
 * and test-run-modal.
 */

import { useState, useMemo, useCallback } from 'react'
import { toast } from 'sonner'
import { CheckCircle2, AlertTriangle, Info } from 'lucide-react'
import { SmartCardRenderer } from '../smart-card-renderer'
import { ConfidenceShield } from '../confidence-shield'
import { useConfetti } from '@/components/ui/confetti-burst'
import { DownloadHub } from '../download-hub'
import { workflowApi } from '@/lib/workflow-api'
import type { OutputSection } from '@/lib/workflow-api'

/** Safely coerce any value to a renderable string — prevents React error #31. */
export function safeStr(v: unknown): string {
    if (v == null) return ''
    if (typeof v === 'string') return v
    if (typeof v === 'number' || typeof v === 'boolean') return String(v)
    return JSON.stringify(v)
}

/** Convert snake_case workflow name to Title Case display name. */
function toDisplayName(name: string): string {
    return name.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())
}

export function ResultDisplay({ data, executionId, documentIds }: { data: Record<string, any>; executionId?: string | null; documentIds?: string[] }) {
    const [showRaw, setShowRaw] = useState(false)
    const { fire: fireConfetti, ConfettiComponent } = useConfetti()

    // Nano-app: persist section edits to backend with error feedback
    const handleSectionUpdate = useCallback((sectionId: string, sectionData: Record<string, any>) => {
        if (!executionId) return
        workflowApi.updateSection(executionId, sectionId, sectionData).catch((err) => {
            const detail = err?.response?.data?.detail || 'Your edits were not saved.'
            toast.error('Failed to save changes', { description: detail })
        })
    }, [executionId])

    const { sections, rawContent, completeness } = useMemo(() => {
        const steps = Object.entries(data)
        const generatorStep = steps.find(([, v]) => v?.content || v?.structured_sections)
        if (!generatorStep) return { sections: null, rawContent: null, completeness: null }

        const stepData = generatorStep[1]
        const directSections = stepData?.structured_sections as OutputSection[] | undefined
        const content = stepData?.content as string | undefined
        const comp = stepData?.completeness as Record<string, any> | undefined

        if (directSections && directSections.length > 0) {
            return { sections: directSections, rawContent: content, completeness: comp ?? null }
        }

        if (content) {
            try {
                const parsed = typeof content === 'string' ? JSON.parse(content) : content
                if (Array.isArray(parsed?.sections) && parsed.sections.length > 0) {
                    return { sections: parsed.sections as OutputSection[], rawContent: null, completeness: comp ?? null }
                }
            } catch {
                // Not JSON — plain text fallback
            }
        }

        return { sections: null, rawContent: content, completeness: null }
    }, [data])

    return (
        <div className="space-y-3 relative">
            <ConfettiComponent />
            <div className="flex items-center gap-2 mb-1">
                <CheckCircle2 size={16} className="text-green-500" />
                <span className="text-sm font-medium text-foreground">Completed</span>
            </div>

            {/* Confidence shield */}
            <ConfidenceShield documentIds={documentIds} />

            {/* Completeness banner */}
            {completeness && completeness.completeness_pct < 100 && (
                <div className={`flex items-center gap-2 rounded-lg px-3 py-2 text-xs ${
                    completeness.completeness_pct >= 70
                        ? 'bg-amber-500/10 text-amber-600 dark:text-amber-400'
                        : 'bg-blue-500/10 text-blue-600 dark:text-blue-400'
                }`}>
                    {completeness.completeness_pct >= 70 ? (
                        <AlertTriangle size={14} className="shrink-0" />
                    ) : (
                        <Info size={14} className="shrink-0" />
                    )}
                    <span>{completeness.note || `Generated ${completeness.total_generated} of ${completeness.total_requested} items.`}</span>
                </div>
            )}

            {/* SmartCardRenderer for structured sections — interactive when executionId present */}
            {sections && sections.length > 0 && (
                <div className="max-h-[50vh] overflow-y-auto rounded-xl">
                    <SmartCardRenderer
                        sections={sections}
                        onSectionUpdate={executionId ? handleSectionUpdate : undefined}
                    />
                </div>
            )}

            {/* Plain content fallback */}
            {!sections && rawContent && (
                <pre className="max-h-[50vh] overflow-y-auto border border-border rounded-xl p-4 text-xs text-foreground
                                whitespace-pre-wrap font-mono bg-background leading-relaxed">
                    {rawContent}
                </pre>
            )}

            {/* No generator output — per-step summary */}
            {!sections && !rawContent && (
                <div className="max-h-[50vh] overflow-y-auto border border-border rounded-xl p-4 space-y-2 bg-background">
                    {Object.entries(data).map(([stepName, stepData]) => (
                        <div key={stepName}>
                            <div className="text-xs font-semibold text-foreground">{toDisplayName(stepName)}</div>
                            <pre className="text-[11px] text-muted-foreground whitespace-pre-wrap mt-0.5">
                                {typeof stepData === 'string' ? stepData : JSON.stringify(stepData, null, 2).slice(0, 500)}
                            </pre>
                        </div>
                    ))}
                </div>
            )}

            {/* Download hub + raw toggle */}
            <div className="flex items-center gap-3">
                <DownloadHub
                    executionId={executionId}
                    hasSections={!!(sections && sections.length > 0)}
                    data={data}
                    sections={sections}
                    onSuccess={fireConfetti}
                />
                <button onClick={() => setShowRaw(!showRaw)} className="text-[10px] text-muted-foreground hover:text-foreground transition-colors">
                    {showRaw ? 'Hide' : 'Show'} raw JSON
                </button>
            </div>
            {showRaw && (
                <pre className="max-h-60 overflow-auto border border-border rounded-xl p-3 text-[11px] text-muted-foreground font-mono bg-background leading-relaxed">
                    {JSON.stringify(data, null, 2)}
                </pre>
            )}
        </div>
    )
}
