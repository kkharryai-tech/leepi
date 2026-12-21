import { cn } from "@/lib/utils"

interface PageContainerProps {
    children: React.ReactNode
    maxWidth?: string
    className?: string
}

export function PageContainer({
    children,
    maxWidth = "max-w-7xl",
    className,
}: PageContainerProps) {
    return (
        <main className={cn("mx-auto px-4 py-6 md:px-6 md:py-8", maxWidth, className)}>
            {children}
        </main>
    )
}
