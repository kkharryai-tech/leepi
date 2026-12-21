import { cn } from "@/lib/utils"

interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
    /**
     * Whether to show shimmer animation
     * @default true
     */
    animate?: boolean
    /**
     * Whether to use the glowing animation variant
     * @default false
     */
    glow?: boolean
}

/**
 * Skeleton component for loading placeholders
 *
 * @example
 * // Text line
 * <Skeleton className="h-4 w-[200px]" />
 *
 * // Avatar
 * <Skeleton className="h-12 w-12 rounded-full" />
 *
 * // Card
 * <Skeleton className="h-[200px] w-full rounded-xl" />
 *
 * // Multiple lines
 * <div className="space-y-2">
 *   <Skeleton className="h-4 w-full" />
 *   <Skeleton className="h-4 w-[80%]" />
 *   <Skeleton className="h-4 w-[60%]" />
 * </div>
 */
function Skeleton({ className, animate = true, glow = false, ...props }: SkeletonProps) {
    return (
        <div
            className={cn(
                "rounded-md bg-muted",
                animate && "animate-shimmer",
                glow && "animate-pulse-glow shadow-glow",
                className
            )}
            {...props}
        />
    )
}

/**
 * Skeleton text for paragraph placeholders
 */
function SkeletonText({
    lines = 3,
    className,
    animate = true,
}: {
    lines?: number
    className?: string
    animate?: boolean
}) {
    return (
        <div className={cn("space-y-2", className)}>
            {Array.from({ length: lines }).map((_, i) => (
                <Skeleton
                    key={i}
                    animate={animate}
                    className={cn(
                        "h-4",
                        i === lines - 1 ? "w-[60%]" : i === lines - 2 ? "w-[80%]" : "w-full"
                    )}
                />
            ))}
        </div>
    )
}

/**
 * Skeleton card for card placeholders
 */
function SkeletonCard({
    className,
    animate = true,
    showAvatar = false,
    showFooter = false,
}: {
    className?: string
    animate?: boolean
    showAvatar?: boolean
    showFooter?: boolean
}) {
    return (
        <div className={cn("rounded-xl border bg-card p-4 space-y-4", className)}>
            {showAvatar && (
                <div className="flex items-center gap-3">
                    <Skeleton animate={animate} className="h-10 w-10 rounded-full" />
                    <div className="space-y-2 flex-1">
                        <Skeleton animate={animate} className="h-4 w-[120px]" />
                        <Skeleton animate={animate} className="h-3 w-[80px]" />
                    </div>
                </div>
            )}
            <Skeleton animate={animate} className="h-[120px] w-full rounded-lg" />
            <SkeletonText lines={2} animate={animate} />
            {showFooter && (
                <div className="flex gap-2 pt-2">
                    <Skeleton animate={animate} className="h-9 w-20 rounded-md" />
                    <Skeleton animate={animate} className="h-9 w-20 rounded-md" />
                </div>
            )}
        </div>
    )
}

/**
 * Skeleton list for repeating items
 */
function SkeletonList({
    count = 5,
    className,
    itemClassName,
    animate = true,
}: {
    count?: number
    className?: string
    itemClassName?: string
    animate?: boolean
}) {
    return (
        <div className={cn("space-y-3", className)}>
            {Array.from({ length: count }).map((_, i) => (
                <div key={i} className={cn("flex items-center gap-3", itemClassName)}>
                    <Skeleton animate={animate} className="h-10 w-10 rounded-lg" />
                    <div className="flex-1 space-y-2">
                        <Skeleton animate={animate} className="h-4 w-[60%]" />
                        <Skeleton animate={animate} className="h-3 w-[40%]" />
                    </div>
                </div>
            ))}
        </div>
    )
}

/**
 * Skeleton table for table placeholders
 */
function SkeletonTable({
    rows = 5,
    columns = 4,
    className,
    animate = true,
}: {
    rows?: number
    columns?: number
    className?: string
    animate?: boolean
}) {
    return (
        <div className={cn("space-y-3", className)}>
            {/* Header */}
            <div className="flex gap-4 pb-2 border-b">
                {Array.from({ length: columns }).map((_, i) => (
                    <Skeleton
                        key={`header-${i}`}
                        animate={animate}
                        className="h-4 flex-1"
                    />
                ))}
            </div>
            {/* Rows */}
            {Array.from({ length: rows }).map((_, rowIndex) => (
                <div key={`row-${rowIndex}`} className="flex gap-4">
                    {Array.from({ length: columns }).map((_, colIndex) => (
                        <Skeleton
                            key={`cell-${rowIndex}-${colIndex}`}
                            animate={animate}
                            className="h-4 flex-1"
                        />
                    ))}
                </div>
            ))}
        </div>
    )
}

export {
    Skeleton,
    SkeletonText,
    SkeletonCard,
    SkeletonList,
    SkeletonTable,
}
