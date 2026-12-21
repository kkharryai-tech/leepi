'use client'

import React from 'react'
import dynamic from 'next/dynamic'
import type { OutputSection } from '@/lib/workflow-api'
import type { SectionProps } from './sections/types'
import {
    HeaderSection,
    TextSection,
    KeyValueSection,
    DataTableSection,
    ListSection,
    AlertSection,
    TimelineSection,
    FlashcardSection,
    QuizSection,
    CitationSection,
} from './sections'
import { SectionErrorBoundary } from './section-error-boundary'

// Heavy sections (recharts) — loaded on demand, only when section type is present
const MetricSection = dynamic(() => import('./sections/metric-section').then(m => ({ default: m.MetricSection })), { ssr: false })
const ChecklistSection = dynamic(() => import('./sections/checklist-section').then(m => ({ default: m.ChecklistSection })), { ssr: false })
const BarChartSection = dynamic(() => import('./sections/bar-chart-section').then(m => ({ default: m.BarChartSection })), { ssr: false })
const PieChartSection = dynamic(() => import('./sections/pie-chart-section').then(m => ({ default: m.PieChartSection })), { ssr: false })
const LineChartSection = dynamic(() => import('./sections/line-chart-section').then(m => ({ default: m.LineChartSection })), { ssr: false })

/**
 * Component registry mapping section type strings to React components.
 * Unknown types fall back to TextSection (renders data.content as markdown).
 */
/** Map layout_hint from Design Agent to CSS class names. */
const LAYOUT_CLASSES: Record<string, string> = {
    full_width: '',
    half_width: 'sm:col-span-1',
    compact: 'py-1',
    hero: 'bg-gradient-to-r from-primary/5 to-primary/10 rounded-xl p-4 border border-primary/20',
}

/** Map emphasis from Design Agent to opacity/scale modifiers. */
const EMPHASIS_CLASSES: Record<string, string> = {
    primary: '',
    secondary: 'opacity-90',
    subtle: 'opacity-75 text-sm',
}

const SECTION_COMPONENTS: Record<string, React.ComponentType<SectionProps>> = {
    header: HeaderSection,
    text: TextSection,
    key_value: KeyValueSection,
    table: DataTableSection,
    metric: MetricSection,
    list: ListSection,
    alert: AlertSection,
    checklist: ChecklistSection,
    timeline: TimelineSection,
    flashcard: FlashcardSection,
    quiz: QuizSection,
    citation: CitationSection,
    chart_bar: BarChartSection,
    chart_pie: PieChartSection,
    chart_line: LineChartSection,
}

interface SmartCardRendererProps {
    /** Ordered array of typed sections from Generator agent structured output. */
    sections: OutputSection[]
    /** Optional report title displayed above all sections. */
    title?: string
    /** Optional subtitle displayed below the title. */
    subtitle?: string
    /** Optional callback for nano-app section edits. Enables interactive mode. */
    onSectionUpdate?: (sectionId: string, data: Record<string, any>) => void
}

/**
 * SmartCardRenderer — dispatches structured JSON sections to typed React components.
 *
 * Reads the `sections` array from the Generator agent's structured JSON output
 * and maps each section to its corresponding component based on the `type` field.
 * Sections are sorted by `order` and wrapped in per-section error boundaries so
 * a malformed section doesn't crash the entire output.
 *
 * Falls back to TextSection for unrecognized section types.
 *
 * @example
 * ```tsx
 * <SmartCardRenderer
 *     sections={result.structuredSections}
 *     title="Patient Summary"
 *     subtitle="Jane Doe - MRN 12345"
 * />
 * ```
 */
export const SmartCardRenderer = React.memo(function SmartCardRenderer({
    sections,
    title,
    subtitle,
    onSectionUpdate,
}: SmartCardRendererProps) {
    // Local state for optimistic UI updates — sections update immediately
    // on edit, then PATCH syncs to backend in the background.
    const [localSections, setLocalSections] = React.useState(sections)

    // Sync from props when sections change externally (e.g. new execution loaded)
    React.useEffect(() => {
        setLocalSections(sections)
    }, [sections])

    // Wrap onSectionUpdate to also update local state (optimistic)
    const handleUpdate = React.useCallback((sectionId: string, data: Record<string, any>) => {
        // Optimistic: update local state immediately so UI re-renders
        setLocalSections(prev =>
            (prev || []).map(s => s.id === sectionId ? { ...s, data } : s)
        )
        // Persist to backend
        if (onSectionUpdate) {
            onSectionUpdate(sectionId, data)
        }
    }, [onSectionUpdate])

    if (!localSections || localSections.length === 0) return null

    // Sort sections by order (ascending) for consistent rendering
    const sorted = [...localSections].sort((a, b) => (a.order ?? 0) - (b.order ?? 0))

    return (
        <div className="space-y-4">
            {/* Report header */}
            {title && (
                <div className="mb-2">
                    <h2 className="text-xl font-bold text-foreground">{title}</h2>
                    {subtitle && (
                        <p className="text-sm text-muted-foreground mt-0.5">{subtitle}</p>
                    )}
                </div>
            )}

            {/* Section cards */}
            {sorted.map((section, idx) => {
                const sectionKey = section.id || `${section.type}-${idx}`
                const Component = SECTION_COMPONENTS[section.type] || TextSection
                const layoutClass = LAYOUT_CLASSES[(section as any).layout_hint] ?? ''
                const emphasisClass = EMPHASIS_CLASSES[(section as any).emphasis] ?? ''
                return (
                    <SectionErrorBoundary key={sectionKey} sectionId={sectionKey}>
                        <div className={`${layoutClass} ${emphasisClass}`.trim() || undefined}>
                            <Component section={section} onUpdate={onSectionUpdate ? handleUpdate : undefined} />
                        </div>
                    </SectionErrorBoundary>
                )
            })}
        </div>
    )
})
