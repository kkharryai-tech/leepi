'use client'

import React, { useMemo } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import {
    BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import type { SectionProps, BarChartData } from './types'
import { CHART_TOOLTIP_STYLE, CHART_LABEL_STYLE, CHART_HEIGHT } from './chart-utils'

const DEFAULT_COLOR = 'hsl(var(--primary))'

/**
 * Renders a bar chart section for comparing categories or discrete values.
 *
 * Uses recharts BarChart with gradient fill, rounded bar corners, and
 * optional axis labels. Sanitizes data by filtering non-finite values.
 * Falls back to empty state message when no valid data is provided.
 *
 * @example
 * data: { series: [{name: "Q1", value: 120}], x_label: "Quarter", y_label: "Revenue" }
 */
export const BarChartSection = React.memo(function BarChartSection({ section }: SectionProps) {
    const data = section.data as BarChartData
    const color = data.color || DEFAULT_COLOR
    const gradientId = `barGrad-${section.id}`

    const sanitizedSeries = useMemo(() => {
        return (data.series || []).filter(
            (item) => item && typeof item.name === 'string' && Number.isFinite(item.value)
        )
    }, [data.series])

    if (sanitizedSeries.length === 0) {
        return (
            <Card>
                <CardHeader className="pb-2">
                    <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
                </CardHeader>
                <CardContent>
                    <p className="text-sm text-muted-foreground text-center py-8">
                        No chart data available
                    </p>
                </CardContent>
            </Card>
        )
    }

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
            </CardHeader>
            <CardContent>
                <ResponsiveContainer width="100%" height={CHART_HEIGHT}>
                    <BarChart data={sanitizedSeries}>
                        <defs>
                            <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                                <stop offset="5%" stopColor={color} stopOpacity={0.8} />
                                <stop offset="95%" stopColor={color} stopOpacity={0.4} />
                            </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" className="stroke-muted/20" />
                        <XAxis
                            dataKey="name"
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            label={data.x_label ? {
                                value: data.x_label, position: 'insideBottom', offset: -5, fontSize: 11,
                            } : undefined}
                        />
                        <YAxis
                            fontSize={12}
                            tickLine={false}
                            axisLine={false}
                            label={data.y_label ? {
                                value: data.y_label, angle: -90, position: 'insideLeft', fontSize: 11,
                            } : undefined}
                        />
                        <Tooltip
                            contentStyle={CHART_TOOLTIP_STYLE}
                            labelStyle={CHART_LABEL_STYLE}
                        />
                        <Bar
                            dataKey="value"
                            fill={`url(#${gradientId})`}
                            radius={[4, 4, 0, 0]}
                        />
                    </BarChart>
                </ResponsiveContainer>
            </CardContent>
        </Card>
    )
})
