import * as React from "react"
import { cn } from "@/lib/utils"

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
    /**
     * Add hover lift effect
     */
    hoverable?: boolean
    /**
     * Add glow effect on hover
     */
    glow?: boolean
}

const Card = React.forwardRef<HTMLDivElement, CardProps>(
    ({ className, hoverable = false, glow = false, ...props }, ref) => (
        <div
            ref={ref}
            className={cn(
                "rounded-xl border bg-card text-card-foreground shadow-sm",
                hoverable && "transition-all duration-200 hover:-translate-y-1 hover:shadow-lg cursor-pointer",
                glow && "hover:shadow-glow",
                className
            )}
            {...props}
        />
    )
)
Card.displayName = "Card"

const CardHeader = React.forwardRef<
    HTMLDivElement,
    React.HTMLAttributes<HTMLDivElement>
>(({ className, ...props }, ref) => (
    <div
        ref={ref}
        className={cn("flex flex-col space-y-1.5 p-6", className)}
        {...props}
    />
))
CardHeader.displayName = "CardHeader"

const CardTitle = React.forwardRef<
    HTMLParagraphElement,
    React.HTMLAttributes<HTMLHeadingElement>
>(({ className, ...props }, ref) => (
    <h3
        ref={ref}
        className={cn(
            "text-xl font-semibold leading-none tracking-tight",
            className
        )}
        {...props}
    />
))
CardTitle.displayName = "CardTitle"

const CardDescription = React.forwardRef<
    HTMLParagraphElement,
    React.HTMLAttributes<HTMLParagraphElement>
>(({ className, ...props }, ref) => (
    <p
        ref={ref}
        className={cn("text-sm text-muted-foreground", className)}
        {...props}
    />
))
CardDescription.displayName = "CardDescription"

const CardContent = React.forwardRef<
    HTMLDivElement,
    React.HTMLAttributes<HTMLDivElement>
>(({ className, ...props }, ref) => (
    <div ref={ref} className={cn("p-6 pt-0", className)} {...props} />
))
CardContent.displayName = "CardContent"

const CardFooter = React.forwardRef<
    HTMLDivElement,
    React.HTMLAttributes<HTMLDivElement>
>(({ className, ...props }, ref) => (
    <div
        ref={ref}
        className={cn("flex items-center p-6 pt-0", className)}
        {...props}
    />
))
CardFooter.displayName = "CardFooter"

/**
 * Glass card with blur effect
 */
const GlassCard = React.forwardRef<HTMLDivElement, CardProps>(
    ({ className, hoverable = false, ...props }, ref) => (
        <div
            ref={ref}
            className={cn(
                "rounded-xl border border-border/50 bg-card/80 backdrop-blur-xl text-card-foreground shadow-lg",
                hoverable && "transition-all duration-200 hover:-translate-y-1 hover:shadow-xl hover:bg-card/90 cursor-pointer",
                className
            )}
            {...props}
        />
    )
)
GlassCard.displayName = "GlassCard"

/**
 * Stat card for dashboard numbers
 */
interface StatCardProps extends React.HTMLAttributes<HTMLDivElement> {
    title: string
    value: string | number
    description?: string
    icon?: React.ReactNode
    trend?: {
        value: number
        label?: string
        positive?: boolean
    }
}

const StatCard = React.forwardRef<HTMLDivElement, StatCardProps>(
    ({ className, title, value, description, icon, trend, ...props }, ref) => (
        <Card
            ref={ref}
            hoverable
            className={cn("p-6", className)}
            {...props}
        >
            <div className="flex items-start justify-between">
                <div className="space-y-1">
                    <p className="text-sm font-medium text-muted-foreground">{title}</p>
                    <p className="text-2xl font-bold tracking-tight">{value}</p>
                    {description && (
                        <p className="text-xs text-muted-foreground">{description}</p>
                    )}
                    {trend && (
                        <div className={cn(
                            "flex items-center gap-1 text-xs font-medium",
                            trend.positive ? "text-green-600 dark:text-green-400" : "text-red-600 dark:text-red-400"
                        )}>
                            <span>{trend.positive ? "↑" : "↓"}</span>
                            <span>{Math.abs(trend.value)}%</span>
                            {trend.label && <span className="text-muted-foreground">{trend.label}</span>}
                        </div>
                    )}
                </div>
                {icon && (
                    <div className="rounded-lg bg-primary/10 p-2.5 text-primary">
                        {icon}
                    </div>
                )}
            </div>
        </Card>
    )
)
StatCard.displayName = "StatCard"

export {
    Card,
    CardHeader,
    CardFooter,
    CardTitle,
    CardDescription,
    CardContent,
    GlassCard,
    StatCard,
}
