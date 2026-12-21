'use client'

import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import type { SectionProps, HeaderData } from './types'

/** Severity badge color map. */
const SEVERITY_COLORS: Record<string, string> = {
    low: 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400',
    medium: 'bg-yellow-100 text-yellow-700 dark:bg-yellow-900/30 dark:text-yellow-400',
    high: 'bg-orange-100 text-orange-700 dark:bg-orange-900/30 dark:text-orange-400',
    critical: 'bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400',
}

/** Gradient background + left border accent per severity. */
const SEVERITY_GRADIENT: Record<string, string> = {
    low: 'border-l-4 border-l-green-400 bg-gradient-to-r from-green-50/50 to-transparent dark:from-green-900/10',
    medium: 'border-l-4 border-l-yellow-400 bg-gradient-to-r from-yellow-50/50 to-transparent dark:from-yellow-900/10',
    high: 'border-l-4 border-l-orange-400 bg-gradient-to-r from-orange-50/50 to-transparent dark:from-orange-900/10',
    critical: 'border-l-4 border-l-red-400 bg-gradient-to-r from-red-50/50 to-transparent dark:from-red-900/10',
}

/**
 * Renders a header/summary section with gradient banner and severity badge.
 * Used for executive summaries, patient overviews, and report headers.
 */
export const HeaderSection = React.memo(function HeaderSection({ section }: SectionProps) {
    const data = section.data as HeaderData
    const gradientClass = data.severity ? SEVERITY_GRADIENT[data.severity] || '' : ''

    return (
        <Card className={gradientClass}>
            <CardHeader className="pb-2">
                <div className="flex items-center justify-between gap-2">
                    <CardTitle className="text-lg">{section.title}</CardTitle>
                    {data.severity && (
                        <span className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium ${SEVERITY_COLORS[data.severity] || SEVERITY_COLORS.low}`}>
                            {data.severity.toUpperCase()}
                        </span>
                    )}
                </div>
            </CardHeader>
            <CardContent>
                <div className="prose prose-sm dark:prose-invert max-w-none">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {data.content || ''}
                    </ReactMarkdown>
                </div>
            </CardContent>
        </Card>
    )
})
