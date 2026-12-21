/**
 * ThinkingSkeleton — Shimmer skeleton loading indicator
 *
 * Renders as a message bubble with shimmering lines inside,
 * used as a unified "thinking" indicator across chat and research.
 */

export function ThinkingSkeleton() {
    return (
        <div className="bg-card border border-border rounded-2xl rounded-bl-none px-4 py-3 shadow-sm space-y-2 w-[260px] animate-pulse-glow">
            <div className="h-3 w-[75%] rounded animate-shimmer" />
            <div className="h-3 w-[90%] rounded animate-shimmer" />
            <div className="h-3 w-[55%] rounded animate-shimmer" />
        </div>
    )
}
