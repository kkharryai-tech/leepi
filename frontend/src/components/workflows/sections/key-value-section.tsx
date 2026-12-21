'use client'

import React from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import type { SectionProps, KeyValueData } from './types'

/**
 * Renders a grid of label-value pairs.
 * Used for demographics, lease terms, invoice fields, specifications.
 */
export const KeyValueSection = React.memo(function KeyValueSection({ section }: SectionProps) {
    const data = section.data as KeyValueData
    const columns = data.columns || 2
    const items = data.items || []

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                <div
                    className="grid gap-3"
                    style={{ gridTemplateColumns: `repeat(${Math.min(columns, 4)}, minmax(0, 1fr))` }}
                >
                    {items.map((item, i) => (
                        <div
                            key={i}
                            className={`rounded-md p-2.5 hover:bg-muted/80 transition-colors ${
                                item.highlight
                                    ? 'border-l-2 border-primary bg-primary/5'
                                    : 'bg-muted/50'
                            }`}
                        >
                            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                                {item.label}
                            </p>
                            <p className="text-base font-semibold text-foreground mt-0.5">
                                {item.value || 'N/A'}
                            </p>
                        </div>
                    ))}
                </div>
            </CardContent>
        </Card>
    )
})
