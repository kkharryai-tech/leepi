/**
 * Barrel export for all section components used by SmartCardRenderer.
 *
 * Each component handles one section type from the structured JSON output.
 * Import the type definitions from './types' for type-safe section data access.
 */

export { HeaderSection } from './header-section'
export { TextSection } from './text-section'
export { KeyValueSection } from './key-value-section'
export { DataTableSection } from './data-table-section'
export { MetricSection } from './metric-section'
export { ListSection } from './list-section'
export { AlertSection } from './alert-section'
export { ChecklistSection } from './checklist-section'
export { TimelineSection } from './timeline-section'
export { FlashcardSection } from './flashcard-section'
export { QuizSection } from './quiz-section'
export { CitationSection } from './citation-section'
export { BarChartSection } from './bar-chart-section'
export { PieChartSection } from './pie-chart-section'
export { LineChartSection } from './line-chart-section'
export type { SectionProps } from './types'
