'use client'

import React from 'react'
import { Card, CardContent } from '@/components/ui/card'
import { TrendingUp, TrendingDown, Minus } from 'lucide-react'
import { PieChart, Pie, Cell, ResponsiveContainer } from 'recharts'
import type { SectionProps, MetricData } from './types'

/** Map trend direction to icon and color. */
const TREND_CONFIG = {
    up: { Icon: TrendingUp, color: 'text-green-600 dark:text-green-400' },
    down: { Icon: TrendingDown, color: 'text-red-600 dark:text-red-400' },
    flat: { Icon: Minus, color: 'text-muted-foreground' },
}

/** Parse a percentage from metric value — returns NaN if not a percentage. */
function parsePercent(value: string | number, unit?: string): number {
    if (unit === '%' || (typeof value === 'string' && value.endsWith('%'))) {
        return parseFloat(String(value))
    }
    return NaN
}

/** Threshold-based color for percentage gauges. */
function percentColor(pct: number): { fill: string; text: string } {
    if (pct >= 80) return { fill: '#22c55e', text: 'text-green-600 dark:text-green-400' }
    if (pct >= 50) return { fill: '#eab308', text: 'text-yellow-600 dark:text-yellow-400' }
    return { fill: '#ef4444', text: 'text-red-600 dark:text-red-400' }
}

/**
 * Renders a single prominent metric value with label and optional trend.
 * When the value is a percentage, shows a mini ring gauge.
 */
export const MetricSection = React.memo(function MetricSection({ section }: SectionProps) {
    const data = section.data as MetricData
    const trend = data.trend
    const trendConfig = trend ? TREND_CONFIG[trend.direction] || TREND_CONFIG.flat : null

    const pct = parsePercent(data.value, data.unit)
    const isPercent = Number.isFinite(pct)
    const color = isPercent ? percentColor(pct) : null
    const gaugeData = isPercent
        ? [{ value: Math.min(pct, 100) }, { value: Math.max(100 - pct, 0) }]
        : null

    return (
        <Card>
            <CardContent className="p-6">
                <div className="flex items-start justify-between">
                    <div className="space-y-1">
                        <p className="text-sm font-medium text-muted-foreground">
                            {section.title}
                        </p>
                        <p className={`text-3xl font-bold tracking-tight ${color?.text || ''}`}>
                            {data.value}{data.unit && !String(data.value).endsWith('%') ? ` ${data.unit}` : ''}
                        </p>
                        <p className="text-sm text-muted-foreground">{data.label}</p>
                        {trendConfig && trend && (
                            <div className={`flex items-center gap-1 text-xs font-medium ${trendConfig.color}`}>
                                <trendConfig.Icon className="h-3.5 w-3.5" />
                                <span>{trend.delta}</span>
                            </div>
                        )}
                    </div>

                    {/* Ring gauge for percentage values */}
                    {isPercent && gaugeData && color && (
                        <div className="relative w-16 h-16 shrink-0">
                            <ResponsiveContainer width="100%" height="100%">
                                <PieChart>
                                    <Pie
                                        data={gaugeData}
                                        cx="50%"
                                        cy="50%"
                                        innerRadius={22}
                                        outerRadius={28}
                                        startAngle={90}
                                        endAngle={-270}
                                        dataKey="value"
                                        stroke="none"
                                    >
                                        <Cell fill={color.fill} />
                                        <Cell fill="hsl(var(--muted))" />
                                    </Pie>
                                </PieChart>
                            </ResponsiveContainer>
                            <span className={`absolute inset-0 flex items-center justify-center text-xs font-bold ${color.text}`}>
                                {Math.round(pct)}%
                            </span>
                        </div>
                    )}
                </div>
            </CardContent>
        </Card>
    )
})
