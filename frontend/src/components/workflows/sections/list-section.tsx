'use client'

import React from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { CheckCircle2, XCircle, AlertTriangle, Info } from 'lucide-react'
import type { SectionProps, ListData } from './types'

/** Map icon names to Lucide components and colors. */
const ICON_MAP: Record<string, { Icon: React.ElementType; color: string }> = {
    check: { Icon: CheckCircle2, color: 'text-green-500 dark:text-green-400' },
    x: { Icon: XCircle, color: 'text-red-500 dark:text-red-400' },
    warning: { Icon: AlertTriangle, color: 'text-amber-500 dark:text-amber-400' },
    info: { Icon: Info, color: 'text-blue-500 dark:text-blue-400' },
}

/**
 * Renders an ordered, unordered, or icon-annotated list.
 * Used for diagnoses, recommendations, action items, key findings.
 */
export const ListSection = React.memo(function ListSection({ section }: SectionProps) {
    const data = section.data as ListData
    const rawItems = data.items || []
    // Normalize: LLM sometimes returns plain strings instead of {text: str} objects
    const items = rawItems.map((item: any) =>
        typeof item === 'string' ? { text: item } : item
    )
    const isOrdered = data.style === 'ordered'

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                {isOrdered ? (
                    <ol className="space-y-2">
                        {items.map((item, i) => {
                            const iconCfg = item.icon ? ICON_MAP[item.icon] : null
                            return (
                                <li key={i} className="flex items-start gap-2 text-sm">
                                    {iconCfg ? (
                                        <iconCfg.Icon className={`h-4 w-4 mt-0.5 shrink-0 ${iconCfg.color}`} />
                                    ) : (
                                        <span className="text-muted-foreground font-medium w-5 shrink-0">
                                            {i + 1}.
                                        </span>
                                    )}
                                    <span className="text-foreground">{item.text}</span>
                                </li>
                            )
                        })}
                    </ol>
                ) : (
                    <ul className="space-y-2">
                        {items.map((item, i) => {
                            const iconCfg = item.icon ? ICON_MAP[item.icon] : null
                            return (
                                <li key={i} className="flex items-start gap-2 text-sm">
                                    {iconCfg ? (
                                        <iconCfg.Icon className={`h-4 w-4 mt-0.5 shrink-0 ${iconCfg.color}`} />
                                    ) : (
                                        <span className="text-muted-foreground mt-1.5 shrink-0">
                                            <span className="block h-1.5 w-1.5 rounded-full bg-current" />
                                        </span>
                                    )}
                                    <span className="text-foreground">{item.text}</span>
                                </li>
                            )
                        })}
                    </ul>
                )}
            </CardContent>
        </Card>
    )
})
