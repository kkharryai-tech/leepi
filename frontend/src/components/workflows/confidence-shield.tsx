/**
 * ConfidenceShield — Visual indicator showing whether workflow results
 * are sourced from user documents or generated from AI knowledge.
 *
 * 2-tier system based on `documentIds`:
 * - Green: documentIds non-empty → "Sourced from your N documents"
 * - Gray: no documentIds → "Generated from AI knowledge"
 */

import { ShieldCheck, Sparkles } from 'lucide-react'
import { cn } from '@/lib/utils'

interface ConfidenceShieldProps {
    documentIds?: string[]
}

export function ConfidenceShield({ documentIds }: ConfidenceShieldProps) {
    const hasDocuments = documentIds && documentIds.length > 0
    const count = documentIds?.length ?? 0

    return (
        <div
            className={cn(
                'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium',
                hasDocuments
                    ? 'bg-green-50 text-green-700 dark:bg-green-900/20 dark:text-green-400'
                    : 'bg-muted text-muted-foreground',
            )}
        >
            {hasDocuments ? (
                <>
                    <ShieldCheck size={13} />
                    Sourced from your {count} document{count !== 1 ? 's' : ''}
                </>
            ) : (
                <>
                    <Sparkles size={13} />
                    Generated from AI knowledge
                </>
            )}
        </div>
    )
}
