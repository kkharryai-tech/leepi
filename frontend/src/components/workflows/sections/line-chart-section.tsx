'use client'

import React, { useMemo } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import {
    LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'
import type { SectionProps, LineChartData, LineChartLineConfig } from './types'
import { CHART_TOOLTIP_STYLE, CHART_LABEL_STYLE, CHART_COLORS, CHART_HEIGHT } from './chart-utils'

/** Default single-line config when data.lines is not provided. */
const DEFAULT_LINE: LineChartLineConfig = {
    dataKey: 'y',
    name: 'Value',
    color: CHART_COLORS[0] as string,
}

/**
 * Renders a line chart section for trends over time or sequential data.
 *
 * Uses recharts LineChart with multi-line support via data.lines config.
 * Each line gets a gradient area fill. Falls back to a single line with
 * dataKey "y" when no lines config is provided. Sanitizes data by filtering
 * entries without a valid x-axis value.
 *
 * @example
 * data: {
 *   series: [{x: "Jan", y: 100}, {x: "Feb", y: 150}],
 *   lines: [{dataKey: "y", name: "Revenue", color: "#10B981"}],
 *   x_label: "Month", y_label: "Amount"
 * }
 */
export const LineChartSection = React.memo(function LineChartSection({ section }: SectionProps) {
    const data = section.data as LineChartData
    const lineConfigs = data.lines && data.lines.length > 0 ? data.lines : [DEFAULT_LINE]

    const sanitizedSeries = useMemo(() => {
        return (data.series || []).filter(
            (item) => item && typeof item.x === 'string' && item.x.length > 0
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
                    <LineChart data={sanitizedSeries}>
                        <CartesianGrid strokeDasharray="3 3" className="stroke-muted/20" />
                        <XAxis
                            dataKey="x"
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
                        {lineConfigs.length > 1 && <Legend />}
                        {lineConfigs.map((line, i) => (
                            <Line
                                key={line.dataKey}
                                type="monotone"
                                dataKey={line.dataKey}
                                name={line.name}
                                stroke={line.color || CHART_COLORS[i % CHART_COLORS.length]}
                                strokeWidth={2}
                                dot={{ r: 3 }}
                                activeDot={{ r: 6 }}
                            />
                        ))}
                    </LineChart>
                </ResponsiveContainer>
            </CardContent>
        </Card>
    )
})
