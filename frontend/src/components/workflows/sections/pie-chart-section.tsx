'use client'

import React, { useMemo } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import {
    PieChart, Pie, Cell, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'
import type { SectionProps, PieChartData } from './types'
import { CHART_TOOLTIP_STYLE, CHART_LABEL_STYLE, CHART_COLORS, CHART_HEIGHT } from './chart-utils'

/**
 * Renders a pie or donut chart section for proportional breakdowns.
 *
 * Uses recharts PieChart with per-slice colors from CHART_COLORS palette.
 * Supports donut mode (inner radius) and optional legend. Sanitizes data
 * by filtering non-finite values. Falls back to empty state when no valid data.
 *
 * @example
 * data: { slices: [{name: "A", value: 45}], show_legend: true, donut: false }
 */
export const PieChartSection = React.memo(function PieChartSection({ section }: SectionProps) {
    const data = section.data as PieChartData
    const showLegend = data.show_legend !== false
    const isDonut = data.donut === true

    const sanitizedSlices = useMemo(() => {
        return (data.slices || []).filter(
            (item) => item && typeof item.name === 'string' && Number.isFinite(item.value)
        )
    }, [data.slices])

    if (sanitizedSlices.length === 0) {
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
                    <PieChart>
                        <Pie
                            data={sanitizedSlices}
                            cx="50%"
                            cy="50%"
                            innerRadius={isDonut ? 60 : 0}
                            outerRadius={80}
                            paddingAngle={sanitizedSlices.length > 1 ? 3 : 0}
                            dataKey="value"
                            nameKey="name"
                            label={({ name, value }) => `${name}: ${value}`}
                        >
                            {sanitizedSlices.map((_, index) => (
                                <Cell
                                    key={`cell-${index}`}
                                    fill={CHART_COLORS[index % CHART_COLORS.length]}
                                />
                            ))}
                        </Pie>
                        <Tooltip
                            contentStyle={CHART_TOOLTIP_STYLE}
                            labelStyle={CHART_LABEL_STYLE}
                        />
                        {showLegend && <Legend />}
                    </PieChart>
                </ResponsiveContainer>
            </CardContent>
        </Card>
    )
})
