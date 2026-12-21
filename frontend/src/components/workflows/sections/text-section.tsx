'use client'

import React from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import type { SectionProps, TextData } from './types'

/**
 * Renders a rich text/markdown section.
 * Used for narrative paragraphs, methodology reviews, clinical assessments.
 */
export const TextSection = React.memo(function TextSection({ section }: SectionProps) {
    const data = section.data as TextData
    // Defensive: LLM may use 'text' or 'description' instead of 'content'
    const content = data.content || (data as any).text || (data as any).description || ''

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                <div className="prose prose-sm dark:prose-invert max-w-none">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {content}
                    </ReactMarkdown>
                </div>
            </CardContent>
        </Card>
    )
})
