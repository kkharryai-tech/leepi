'use client'

import React, { useCallback, useRef } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { CheckCircle2, XCircle } from 'lucide-react'
import { PieChart, Pie, Cell, ResponsiveContainer } from 'recharts'
import type { SectionProps, ChecklistData } from './types'

/** Threshold-based color for checklist gauges. */
function gaugeColor(pct: number): { fill: string; text: string } {
    if (pct >= 80) return { fill: '#22c55e', text: 'text-green-600 dark:text-green-400' }
    if (pct >= 50) return { fill: '#eab308', text: 'text-yellow-600 dark:text-yellow-400' }
    return { fill: '#ef4444', text: 'text-red-600 dark:text-red-400' }
}

/**
 * Renders a pass/fail compliance checklist with ring gauge summary.
 * When onUpdate is provided (nano-app mode), items are clickable to toggle state.
 */
export const ChecklistSection = React.memo(function ChecklistSection({ section, onUpdate }: SectionProps) {
    const data = section.data as ChecklistData
    const items = data.items || []
    const passed = data.passed ?? items.filter(i => i.passed).length
    const total = data.total ?? items.length
    const passPercent = total > 0 ? Math.round((passed / total) * 100) : 0

    const color = gaugeColor(passPercent)
    const gaugeData = [
        { value: Math.min(passPercent, 100) },
        { value: Math.max(100 - passPercent, 0) },
    ]

    // #6: Debounce rapid clicks to prevent race conditions
    const pendingRef = useRef(false)
    const handleToggle = useCallback((index: number) => {
        if (!onUpdate || pendingRef.current) return
        pendingRef.current = true
        // #18: Ensure boolean type for passed field
        const currentPassed = items[index]?.passed === true
        const newItems = items.map((item, i) =>
            i === index ? { ...item, passed: !currentPassed } : item
        )
        const newPassedCount = newItems.filter(i => i.passed === true).length
        onUpdate(section.id, {
            ...data,
            items: newItems,
            passed: newPassedCount,
            pass_rate: total > 0 ? newPassedCount / total : 0,
        })
        setTimeout(() => { pendingRef.current = false }, 300)
    }, [onUpdate, items, data, section.id, total])

    return (
        <Card>
            <CardHeader className="pb-2">
                <div className="flex items-center justify-between">
                    <div>
                        <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
                        <span className={`text-sm font-bold ${color.text}`}>
                            {passed}/{total} passed
                        </span>
                    </div>

                    {/* Ring gauge */}
                    <div className="relative w-14 h-14 shrink-0">
                        <ResponsiveContainer width="100%" height="100%">
                            <PieChart>
                                <Pie
                                    data={gaugeData}
                                    cx="50%"
                                    cy="50%"
                                    innerRadius={20}
                                    outerRadius={26}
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
                            {passPercent}%
                        </span>
                    </div>
                </div>
            </CardHeader>
            <CardContent>
                {/* Checklist items */}
                <div className="space-y-1.5">
                    {items.map((item, i) => (
                        <div
                            key={i}
                            className={`flex items-start gap-2 text-sm ${onUpdate ? 'cursor-pointer hover:bg-accent/50 rounded px-1 py-0.5 -mx-1 transition-colors' : ''}`}
                            onClick={() => handleToggle(i)}
                            role={onUpdate ? 'button' : undefined}
                            tabIndex={onUpdate ? 0 : undefined}
                            onKeyDown={onUpdate ? (e) => { if (e.key === 'Enter' || e.key === ' ') handleToggle(i) } : undefined}
                        >
                            {item.passed ? (
                                <CheckCircle2 className="h-4 w-4 mt-0.5 shrink-0 text-green-500 dark:text-green-400" />
                            ) : (
                                <XCircle className="h-4 w-4 mt-0.5 shrink-0 text-red-500 dark:text-red-400" />
                            )}
                            <span className={item.passed ? 'text-foreground' : 'text-red-700 dark:text-red-300 font-medium'}>
                                {item.requirement}
                            </span>
                            {item.category && (
                                <span className="ml-auto text-xs text-muted-foreground">
                                    {item.category}
                                </span>
                            )}
                        </div>
                    ))}
                </div>
            </CardContent>
        </Card>
    )
})
