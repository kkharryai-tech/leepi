/**
 * StudioSuggestionPill — context-aware action pill that bridges Chat → Studio.
 *
 * Renders below the latest assistant message when a workflow template matches
 * the current conversation exchange. Clicking navigates to /studio with the
 * matched template pre-loaded in RunPanel.
 */

'use client'

import { useRouter } from 'next/navigation'
import { Sparkles, ArrowRight } from 'lucide-react'
import { useWorkflowBuilderStore } from '@/stores/workflow-builder-store'
import { trackEvent } from '@/lib/analytics'
import type { StudioSuggestion } from '@/lib/studio-suggestion-classifier'

interface StudioSuggestionPillProps {
    suggestion: StudioSuggestion
    selectedDocumentIds: string[]
}

export function StudioSuggestionPill({
    suggestion,
    selectedDocumentIds,
}: StudioSuggestionPillProps) {
    const router = useRouter()

    const handleClick = () => {
        const { template } = suggestion

        // Pre-load RunPanel with the matched template config + document selections
        useWorkflowBuilderStore.getState().startRun({
            prompt: template.prompt,
            displayName: template.displayName,
            description: template.description,
            documentIds: selectedDocumentIds,
        })

        trackEvent('studio_suggestion_clicked', { templateName: template.displayName })
        router.push('/studio')
    }

    return (
        <button
            onClick={handleClick}
            className="mt-2 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium
                bg-primary/5 border border-primary/20 text-primary
                hover:bg-primary/10 hover:border-primary/30 hover:shadow-sm
                transition-all duration-200 animate-in fade-in slide-in-from-bottom-1 duration-500"
        >
            <Sparkles className="w-3.5 h-3.5" />
            <span>{suggestion.actionLabel}</span>
            <ArrowRight className="w-3 h-3" />
        </button>
    )
}
