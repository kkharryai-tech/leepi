'use client'

import React from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import type { SectionProps, TimelineData } from './types'

/** Status-to-color map for timeline dots and badges. */
const STATUS_COLORS: Record<string, { dot: string; badge: string; pulse?: boolean }> = {
    complete: { dot: 'bg-green-500', badge: 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400' },
    completed: { dot: 'bg-green-500', badge: 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400' },
    done: { dot: 'bg-green-500', badge: 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-400' },
    in_progress: { dot: 'bg-yellow-500', badge: 'bg-yellow-100 text-yellow-700 dark:bg-yellow-900/30 dark:text-yellow-400', pulse: true },
    pending: { dot: 'bg-gray-400', badge: 'bg-gray-100 text-gray-600 dark:bg-gray-800 dark:text-gray-400' },
    failed: { dot: 'bg-red-500', badge: 'bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400' },
    error: { dot: 'bg-red-500', badge: 'bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-400' },
}

const DEFAULT_STATUS: { dot: string; badge: string; pulse?: boolean } = { dot: 'border-2 border-primary bg-background', badge: 'bg-muted text-muted-foreground' }

/**
 * Renders a vertical timeline of chronological events with colored status dots.
 * Used for title chain of ownership, discharge plans, career progression.
 */
export const TimelineSection = React.memo(function TimelineSection({ section }: SectionProps) {
    const data = section.data as TimelineData
    const events = data.events || []

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                <div className="relative pl-6">
                    {/* Gradient connecting line */}
                    {events.length > 1 && (
                        <div className="absolute left-[7px] top-2 bottom-2 w-px bg-gradient-to-b from-primary/40 via-border to-border" />
                    )}

                    <div className="space-y-4">
                        {events.map((event, i) => {
                            const statusKey = event.status?.toLowerCase().replace(/\s+/g, '_')
                            const colors = (statusKey && STATUS_COLORS[statusKey]) || DEFAULT_STATUS

                            return (
                                <div key={i} className="relative">
                                    {/* Timeline dot — colored by status */}
                                    <div className={`absolute -left-6 top-1.5 h-3.5 w-3.5 rounded-full ${colors.dot} ${colors.pulse ? 'animate-pulse' : ''}`} />

                                    <div className="min-w-0">
                                        <div className="flex items-baseline gap-2 flex-wrap">
                                            <span className="text-xs font-medium text-muted-foreground">
                                                {event.date}
                                            </span>
                                            {event.status && (
                                                <span className={`inline-flex items-center px-1.5 py-0.5 rounded text-[10px] font-medium ${colors.badge}`}>
                                                    {event.status}
                                                </span>
                                            )}
                                        </div>
                                        <p className="text-sm font-medium text-foreground mt-0.5">
                                            {event.title}
                                        </p>
                                        {event.description && (
                                            <p className="text-xs text-muted-foreground mt-0.5">
                                                {event.description}
                                            </p>
                                        )}
                                    </div>
                                </div>
                            )
                        })}
                    </div>
                </div>
            </CardContent>
        </Card>
    )
})
