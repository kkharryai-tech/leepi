import { cn } from "@/lib/utils"

interface SimplePageHeaderProps {
    leftButton?: React.ReactNode
    rightButtons?: React.ReactNode
    className?: string
}

export function SimplePageHeader({
    leftButton,
    rightButtons,
    className,
}: SimplePageHeaderProps) {
    return (
        <header className={cn("border-b border-border bg-background", className)}>
            <div className="max-w-6xl mx-auto px-6 py-4 flex justify-between items-center">
                <div className="flex items-center">{leftButton}</div>
                <div className="flex items-center gap-3">{rightButtons}</div>
            </div>
        </header>
    )
}
