'use client'

import React, { useCallback } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { Copy, Check } from 'lucide-react'
import type { SectionProps, CitationData } from './types'

/**
 * Renders formatted bibliographic citation entries with copy-to-clipboard.
 * Used for citation formatter workflows in the education/research verticals.
 */
export const CitationSection = React.memo(function CitationSection({ section }: SectionProps) {
    const data = section.data as CitationData
    const entries = data.entries || []
    const [copiedIdx, setCopiedIdx] = React.useState<number | null>(null)

    const handleCopy = useCallback(async (text: string, idx: number) => {
        try {
            await navigator.clipboard.writeText(text)
            setCopiedIdx(idx)
            setTimeout(() => setCopiedIdx(null), 2000)
        } catch {
            // Clipboard API may fail in some contexts — silent fallback
        }
    }, [])

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                <div className="space-y-3">
                    {entries.map((entry, i) => (
                        <div
                            key={i}
                            className="group relative rounded-md border border-border p-3 hover:border-primary/30 transition-colors"
                        >
                            {/* Hanging indent style for citation text */}
                            <p className="text-sm text-foreground pl-6 -indent-6 leading-relaxed">
                                {entry.formatted}
                            </p>

                            {/* Style badge + copy button */}
                            <div className="flex items-center justify-between mt-2">
                                <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                                    {entry.style}
                                </span>
                                <button
                                    onClick={() => handleCopy(entry.formatted, i)}
                                    className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground opacity-0 group-hover:opacity-100 transition-opacity"
                                >
                                    {copiedIdx === i ? (
                                        <><Check className="h-3 w-3" /> Copied</>
                                    ) : (
                                        <><Copy className="h-3 w-3" /> Copy</>
                                    )}
                                </button>
                            </div>
                        </div>
                    ))}
                </div>
            </CardContent>
        </Card>
    )
})
