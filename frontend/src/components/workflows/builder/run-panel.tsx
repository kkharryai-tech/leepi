/**
 * RunPanel — Inline run panel for executing any workflow card.
 *
 * Shows card name + description, document selector, optional additional
 * instructions, and a Run button. Combines the curated prompt (hidden)
 * with user's optional instructions and calls generateAndRun().
 *
 * After Run is clicked, view switches to 'results' and GenerateAndRunResults
 * handles progress display and result rendering.
 */
'use client'

import { useMemo, useState } from 'react'
import { ChevronLeft, FileText, Play, Sparkles } from 'lucide-react'
import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'

export function RunPanel() {
    const { runConfig, generateAndRun, backToLanding } = useWorkflowBuilderStore()
    const { data: documents = [] } = useDocumentsQuery()

    const [selectedDocIds, setSelectedDocIds] = useState<string[]>(runConfig?.documentIds ?? [])
    const [additionalInstructions, setAdditionalInstructions] = useState('')
    const [validationError, setValidationError] = useState('')

    const availableDocs = useMemo(
        () => documents.filter((d) => d.status === 'completed'),
        [documents],
    )

    if (!runConfig) return null

    const toggleDoc = (id: string) => {
        setValidationError('')
        setSelectedDocIds((prev) =>
            prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
        )
    }

    const handleRun = () => {
        if (selectedDocIds.length === 0) {
            setValidationError('Please select at least one source')
            return
        }
        setValidationError('')

        // Combine curated prompt + user's additional instructions
        let prompt = runConfig.prompt
        const extra = additionalInstructions.trim()
        if (extra) {
            prompt = `${prompt}\n\nAdditional instructions: ${extra}`
        }

        generateAndRun(prompt, selectedDocIds)
    }

    return (
        <div className="flex-1 overflow-y-auto flex flex-col items-center px-4 py-6 sm:px-6 sm:py-10 bg-muted/30">
            <div className="w-full max-w-lg">
                {/* Back button */}
                <button
                    onClick={backToLanding}
                    className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors mb-6"
                    data-testid="run-panel-back"
                >
                    <ChevronLeft size={14} />
                    Back to Studio
                </button>

                {/* Card header */}
                <div className="mb-4 sm:mb-6">
                    <div className="flex items-center gap-3 mb-2">
                        <div className="w-10 h-10 rounded-xl bg-primary/10 flex items-center justify-center shrink-0">
                            <Sparkles size={18} className="text-primary" />
                        </div>
                        <div className="min-w-0">
                            <h2 className="text-base sm:text-lg font-bold text-foreground truncate" data-testid="run-panel-title">
                                {runConfig.displayName}
                            </h2>
                        </div>
                    </div>
                </div>

                {/* Document selector */}
                <div className="mb-5">
                    <div className="flex items-center justify-between mb-1.5">
                        <label className="text-xs font-medium text-foreground">
                            Sources ({selectedDocIds.length}/{availableDocs.length})
                        </label>
                        <div className="flex gap-2">
                            <button
                                onClick={() => { setSelectedDocIds(availableDocs.map((d) => d.id)); setValidationError('') }}
                                className="text-[10px] text-primary hover:underline"
                                data-testid="select-all-docs"
                            >
                                Select all
                            </button>
                            <button
                                onClick={() => setSelectedDocIds([])}
                                className="text-[10px] text-muted-foreground hover:underline"
                                data-testid="clear-docs"
                            >
                                Clear
                            </button>
                        </div>
                    </div>
                    {availableDocs.length === 0 ? (
                        <div className="text-xs text-muted-foreground py-4 text-center border border-dashed border-border rounded-xl" data-testid="no-docs-message">
                            No sources available. Upload documents first.
                        </div>
                    ) : (
                        <div className="max-h-48 overflow-y-auto border border-border rounded-xl p-2 space-y-0.5" data-testid="doc-list">
                            {availableDocs.map((doc) => (
                                <label
                                    key={doc.id}
                                    className="flex items-center gap-2 text-sm cursor-pointer px-2 py-1.5 rounded-lg hover:bg-muted transition-colors"
                                >
                                    <input
                                        type="checkbox"
                                        checked={selectedDocIds.includes(doc.id)}
                                        onChange={() => toggleDoc(doc.id)}
                                        className="rounded border-border"
                                    />
                                    <FileText size={14} className="text-muted-foreground shrink-0" />
                                    <span className="truncate text-foreground">{doc.title}</span>
                                </label>
                            ))}
                        </div>
                    )}
                    {validationError && (
                        <p className="text-xs text-destructive mt-1.5" data-testid="doc-validation-error">
                            {validationError}
                        </p>
                    )}
                </div>

                {/* Additional instructions (optional) */}
                <div className="mb-6">
                    <label className="text-xs font-medium text-foreground mb-1.5 block">
                        Additional instructions <span className="text-muted-foreground font-normal">(optional)</span>
                    </label>
                    <textarea
                        value={additionalInstructions}
                        onChange={(e) => setAdditionalInstructions(e.target.value)}
                        placeholder="e.g. Focus on Q4 revenue and customer growth"
                        rows={2}
                        className="w-full px-3 py-2.5 rounded-xl border border-border bg-background text-sm text-foreground
                                   outline-none transition-colors focus:border-primary focus:ring-2 focus:ring-primary/10 resize-none"
                        data-testid="additional-instructions"
                    />
                </div>

                {/* Action buttons */}
                <div className="flex flex-col sm:flex-row sm:justify-end gap-2">
                    <button
                        onClick={handleRun}
                        className="w-full sm:w-auto order-first sm:order-last px-5 py-2 rounded-xl text-xs font-semibold bg-primary text-white hover:bg-primary/90
                                   flex items-center justify-center gap-1.5 transition-colors shadow-sm min-h-[44px]"
                        data-testid="run-button"
                    >
                        <Play size={12} />
                        Run
                    </button>
                    <button
                        onClick={backToLanding}
                        className="w-full sm:w-auto px-4 py-2 rounded-xl text-xs font-medium text-muted-foreground hover:bg-muted transition-colors"
                    >
                        Cancel
                    </button>
                </div>
            </div>
        </div>
    )
}
