import * as React from "react"
import { motion, useSpring, useTransform, useInView } from "framer-motion"
import { cn } from "@/lib/utils"

interface AnimatedNumberProps {
    /**
     * The target value to animate to
     */
    value: number
    /**
     * Duration of the animation in seconds
     * @default 1.5
     */
    duration?: number
    /**
     * Delay before animation starts in seconds
     * @default 0
     */
    delay?: number
    /**
     * Number of decimal places to show
     * @default 0
     */
    decimals?: number
    /**
     * Prefix to show before the number (e.g., "$")
     */
    prefix?: string
    /**
     * Suffix to show after the number (e.g., "%")
     */
    suffix?: string
    /**
     * Whether to format with thousand separators
     * @default true
     */
    formatNumber?: boolean
    /**
     * Whether to animate only when in view
     * @default true
     */
    animateOnView?: boolean
    /**
     * CSS class for the container
     */
    className?: string
}

/**
 * AnimatedNumber component for count-up effects
 *
 * @example
 * // Basic usage
 * <AnimatedNumber value={1234} />
 *
 * // With formatting
 * <AnimatedNumber value={99.5} prefix="$" suffix="/mo" decimals={2} />
 *
 * // With percentage
 * <AnimatedNumber value={85} suffix="%" />
 */
export function AnimatedNumber({
    value,
    duration = 1.5,
    delay = 0,
    decimals = 0,
    prefix = "",
    suffix = "",
    formatNumber = true,
    animateOnView = true,
    className,
}: AnimatedNumberProps) {
    const ref = React.useRef<HTMLSpanElement>(null)
    const isInView = useInView(ref, { once: true, margin: "-50px" })

    const spring = useSpring(0, {
        duration: duration * 1000,
        bounce: 0,
    })

    const display = useTransform(spring, (current) => {
        const formatted = current.toFixed(decimals)
        if (formatNumber) {
            const parts = formatted.split(".")
            parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",")
            return parts.join(".")
        }
        return formatted
    })

    React.useEffect(() => {
        if (!animateOnView || isInView) {
            const timer = setTimeout(() => {
                spring.set(value)
            }, delay * 1000)
            return () => clearTimeout(timer)
        }
    }, [spring, value, delay, isInView, animateOnView])

    return (
        <span ref={ref} className={cn("tabular-nums", className)}>
            {prefix}
            <motion.span>{display}</motion.span>
            {suffix}
        </span>
    )
}

/**
 * AnimatedPercentage with a circular progress indicator
 */
interface AnimatedPercentageProps {
    value: number
    size?: number
    strokeWidth?: number
    duration?: number
    className?: string
    showValue?: boolean
}

export function AnimatedPercentage({
    value,
    size = 60,
    strokeWidth = 4,
    duration = 1.5,
    className,
    showValue = true,
}: AnimatedPercentageProps) {
    const ref = React.useRef<SVGSVGElement>(null)
    const isInView = useInView(ref, { once: true, margin: "-50px" })

    const radius = (size - strokeWidth) / 2
    const circumference = radius * 2 * Math.PI

    const progress = useSpring(0, {
        duration: duration * 1000,
        bounce: 0,
    })

    const strokeDashoffset = useTransform(
        progress,
        (p) => circumference - (p / 100) * circumference
    )

    React.useEffect(() => {
        if (isInView) {
            progress.set(value)
        }
    }, [progress, value, isInView])

    return (
        <div className={cn("relative inline-flex items-center justify-center", className)}>
            <svg
                ref={ref}
                width={size}
                height={size}
                viewBox={`0 0 ${size} ${size}`}
                className="-rotate-90"
            >
                {/* Background circle */}
                <circle
                    cx={size / 2}
                    cy={size / 2}
                    r={radius}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={strokeWidth}
                    className="text-muted/30"
                />
                {/* Progress circle */}
                <motion.circle
                    cx={size / 2}
                    cy={size / 2}
                    r={radius}
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={strokeWidth}
                    strokeLinecap="round"
                    className="text-primary"
                    style={{
                        strokeDasharray: circumference,
                        strokeDashoffset,
                    }}
                />
            </svg>
            {showValue && (
                <div className="absolute inset-0 flex items-center justify-center">
                    <AnimatedNumber
                        value={value}
                        suffix="%"
                        duration={duration}
                        className="text-sm font-semibold"
                    />
                </div>
            )}
        </div>
    )
}

/**
 * Animated counter that counts from startValue to endValue
 */
interface CounterProps {
    startValue?: number
    endValue: number
    duration?: number
    className?: string
    onComplete?: () => void
}

export function Counter({
    startValue = 0,
    endValue,
    duration = 2,
    className,
    onComplete,
}: CounterProps) {
    const [displayValue, setDisplayValue] = React.useState(startValue)
    const ref = React.useRef<HTMLSpanElement>(null)
    const isInView = useInView(ref, { once: true })

    React.useEffect(() => {
        if (!isInView) return

        const startTime = Date.now()
        const difference = endValue - startValue

        const animate = () => {
            const elapsed = Date.now() - startTime
            const progress = Math.min(elapsed / (duration * 1000), 1)

            // Easing function (ease-out-expo)
            const eased = 1 - Math.pow(1 - progress, 3)

            const current = Math.round(startValue + difference * eased)
            setDisplayValue(current)

            if (progress < 1) {
                requestAnimationFrame(animate)
            } else {
                onComplete?.()
            }
        }

        requestAnimationFrame(animate)
    }, [startValue, endValue, duration, isInView, onComplete])

    return (
        <span ref={ref} className={cn("tabular-nums", className)}>
            {displayValue.toLocaleString()}
        </span>
    )
}

export default AnimatedNumber
