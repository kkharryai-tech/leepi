/**
 * Shared constants for chart section components (chart_bar, chart_pie, chart_line).
 *
 * Centralizes tooltip styling and color palette so all charts use consistent
 * theming aligned with the project's CSS variable design system.
 */

/** Recharts Tooltip contentStyle — matches usage-chart.tsx and cost-breakdown.tsx patterns. */
export const CHART_TOOLTIP_STYLE: React.CSSProperties = {
    backgroundColor: 'hsl(var(--background))',
    border: '1px solid hsl(var(--border))',
    borderRadius: 'var(--radius)',
}

/** Label style for Tooltip — uses foreground color. */
export const CHART_LABEL_STYLE: React.CSSProperties = {
    color: 'hsl(var(--foreground))',
}

/** 8-color palette for multi-series charts — CSS variable primary/secondary + 6 fixed colors. */
export const CHART_COLORS = [
    'hsl(var(--primary))',
    'hsl(var(--secondary))',
    '#3B82F6',
    '#10B981',
    '#F59E0B',
    '#EF4444',
    '#8B5CF6',
    '#EC4899',
] as const

/** Default chart height in pixels — consistent across all chart sections. */
export const CHART_HEIGHT = 250
