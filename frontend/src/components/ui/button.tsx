import * as React from "react"
import { Slot } from "@radix-ui/react-slot"
import { cva, type VariantProps } from "class-variance-authority"
import { Loader2 } from "lucide-react"
import { cn } from "@/lib/utils"

const buttonVariants = cva(
    "relative inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-medium ring-offset-background transition-all active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50",
    {
        variants: {
            variant: {
                default:
                    "bg-primary text-primary-foreground shadow-sm hover:bg-primary/90 hover:shadow-lg hover:shadow-primary/20",
                destructive:
                    "bg-destructive text-destructive-foreground shadow-sm hover:bg-destructive/90 hover:shadow-md",
                outline:
                    "border border-input bg-background shadow-sm hover:bg-accent hover:text-accent-foreground hover:shadow-md hover:border-accent",
                secondary:
                    "bg-secondary text-secondary-foreground shadow-sm hover:bg-secondary/80 hover:shadow-md",
                ghost:
                    "hover:bg-accent hover:text-accent-foreground",
                link:
                    "text-primary underline-offset-4 hover:underline",
                glow:
                    "bg-gradient-to-r from-primary to-[hsl(var(--primary-400))] text-primary-foreground shadow-sm hover:shadow-glow-strong",
            },
            size: {
                default: "h-10 px-4 py-2",
                sm: "h-9 rounded-md px-3 text-xs",
                lg: "h-11 rounded-lg px-8 text-base",
                xl: "h-12 rounded-lg px-10 text-base",
                icon: "h-10 w-10",
                "icon-sm": "h-8 w-8",
                "icon-lg": "h-12 w-12",
            },
        },
        defaultVariants: {
            variant: "default",
            size: "default",
        },
    }
)

export interface ButtonProps
    extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
    asChild?: boolean
    /**
     * Show loading spinner
     */
    loading?: boolean
    /**
     * Text to show when loading (optional)
     */
    loadingText?: string
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
    ({ className, variant, size, asChild = false, loading = false, loadingText, children, disabled, ...props }, ref) => {
        const Comp = asChild ? Slot : "button"
        const isDisabled = disabled || loading

        return (
            <Comp
                className={cn(
                    buttonVariants({ variant, size }),
                    // Add hover scale effect (except for link and ghost variants)
                    variant !== "link" && variant !== "ghost" && "hover:scale-[1.02] active:scale-[0.98]",
                    className
                )}
                ref={ref}
                disabled={isDisabled}
                {...props}
            >
                {loading ? (
                    <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        {loadingText && <span>{loadingText}</span>}
                        {!loadingText && children}
                    </>
                ) : (
                    children
                )}
            </Comp>
        )
    }
)
Button.displayName = "Button"

/**
 * Icon button with proper sizing
 */
export interface IconButtonProps extends ButtonProps {
    "aria-label": string
}

const IconButton = React.forwardRef<HTMLButtonElement, IconButtonProps>(
    ({ className, size = "icon", ...props }, ref) => {
        return (
            <Button
                ref={ref}
                size={size}
                className={cn("p-0", className)}
                {...props}
            />
        )
    }
)
IconButton.displayName = "IconButton"

export { Button, IconButton, buttonVariants }
