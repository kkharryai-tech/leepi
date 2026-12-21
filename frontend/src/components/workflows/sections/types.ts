/**
 * TypeScript interfaces for structured output section data shapes.
 *
 * Each section type in the SmartCardRenderer has a corresponding data
 * interface defining its expected payload. The frontend components use
 * these for type-safe access to section data.
 */

import type { OutputSection } from '@/lib/workflow-api'

/** Callback to persist section data changes to the backend. */
export type OnSectionUpdate = (sectionId: string, data: Record<string, any>) => void

/** Shared props interface for all section components. */
export interface SectionProps {
    section: OutputSection
    /** Optional callback for nano-app interactive editing. */
    onUpdate?: OnSectionUpdate
}

/** header — Executive summary with optional severity badge. */
export interface HeaderData {
    content: string
    severity?: 'low' | 'medium' | 'high' | 'critical' | null
}

/** text — Rich narrative paragraph with markdown support. */
export interface TextData {
    content: string
}

/** key_value — Grid of label-value pairs. */
export interface KeyValueItem {
    label: string
    value: string
    highlight?: boolean
}
export interface KeyValueData {
    items: KeyValueItem[]
    columns?: number
}

/** table — Data table with headers, rows, and optional highlighting. */
export interface TableData {
    headers: string[]
    rows: string[][]
    highlight_rows?: number[]
    footer?: string
}

/** metric — Single prominent number with label and trend. */
export interface MetricData {
    value: string | number
    label: string
    unit?: string
    trend?: {
        direction: 'up' | 'down' | 'flat'
        delta: string
    }
}

/** list — Ordered, unordered, or icon-annotated list. */
export interface ListItem {
    text: string
    icon?: 'check' | 'x' | 'warning' | 'info' | null
}
export interface ListData {
    style: 'ordered' | 'unordered' | 'checklist'
    items: ListItem[]
}

/** alert — Warning/info/success/error banner. */
export interface AlertData {
    variant: 'info' | 'warning' | 'success' | 'error'
    message: string
    details?: string
}

/** checklist — Pass/fail compliance checklist with progress. */
export interface ChecklistItem {
    requirement: string
    passed: boolean
    category?: string
}
export interface ChecklistData {
    pass_rate: number
    total: number
    passed: number
    items: ChecklistItem[]
}

/** timeline — Chronological sequence of events. */
export interface TimelineEvent {
    date: string
    title: string
    description?: string
    status?: string
}
export interface TimelineData {
    events: TimelineEvent[]
}

/** flashcard — Question/answer study cards. */
export interface FlashcardItem {
    id: number
    question: string
    answer: string
    topic?: string
    difficulty?: 'easy' | 'medium' | 'hard'
}
export interface FlashcardData {
    cards: FlashcardItem[]
}

/** quiz — Multiple choice questions with answers. */
export interface QuizQuestion {
    id: number
    question: string
    choices: Record<string, string>
    correct_answer: string
    explanation: string
}
export interface QuizData {
    questions: QuizQuestion[]
}

/** citation — Formatted bibliographic entries. */
export interface CitationEntry {
    formatted: string
    style: string
    raw?: Record<string, any>
}
export interface CitationData {
    entries: CitationEntry[]
}

/** chart_bar — Bar chart for comparing categories. */
export interface BarChartSeriesItem {
    name: string
    value: number
    [key: string]: string | number
}
export interface BarChartData {
    series: BarChartSeriesItem[]
    x_label?: string
    y_label?: string
    color?: string
}

/** chart_pie — Pie or donut chart for proportional breakdowns. */
export interface PieChartSlice {
    name: string
    value: number
    [key: string]: string | number
}
export interface PieChartData {
    slices: PieChartSlice[]
    show_legend?: boolean
    donut?: boolean
}

/** chart_line — Line chart for trends over time. */
export interface LineChartSeriesItem {
    x: string
    y: number
    [key: string]: string | number
}
export interface LineChartLineConfig {
    dataKey: string
    name: string
    color: string
}
export interface LineChartData {
    series: LineChartSeriesItem[]
    lines?: LineChartLineConfig[]
    x_label?: string
    y_label?: string
}
