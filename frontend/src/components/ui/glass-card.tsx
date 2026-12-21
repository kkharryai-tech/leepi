import { cn } from "@/lib/utils"
import { motion, HTMLMotionProps } from "framer-motion"
import React, { forwardRef } from "react"

interface GlassCardProps extends HTMLMotionProps<"div"> {
    gradient?: boolean
}

export const GlassCard = forwardRef<HTMLDivElement, GlassCardProps>(
    ({ className, children, gradient = false, ...props }, ref) => {
        return (
            <motion.div
                ref={ref}
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4, ease: "easeOut" }}
                className={cn(
                    "relative overflow-hidden rounded-xl border border-white/10 bg-black/40 backdrop-blur-md shadow-xl",
                    gradient && "bg-gradient-to-br from-white/5 to-white/0",
                    className
                )}
                {...props}
            >
                {/* Optional subtle gradient overlay */}
                <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/20 to-transparent opacity-50" />

                {/* Content */}
                <div className="relative z-10">
                    {children as React.ReactNode}
                </div>
            </motion.div>
        )
    }
)
GlassCard.displayName = "GlassCard"
