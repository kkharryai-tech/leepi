import * as Tooltip from '@radix-ui/react-tooltip'
import { cn } from '@/lib/utils'
import { cleanDocumentTitle } from '@/lib/format-utils'
import { Globe, FileText } from 'lucide-react'
import { SourceAttribution } from '@/types/citations'

interface CitationTooltipProps {
    sources: SourceAttribution[]
    children: React.ReactNode
}

function extractDomainFromUrl(url: string): string {
    try {
        return new URL(url).hostname
    } catch {
        return url.slice(0, 30)
    }
}

function SourceRow({ source }: { source: SourceAttribution }) {
    const isWeb = source.type === 'web'

    return (
        <div className="space-y-1">
            <div className="flex items-center gap-1.5">
                {isWeb
                    ? <Globe className="h-3 w-3 text-primary shrink-0" />
                    : <FileText className="h-3 w-3 text-muted-foreground shrink-0" />}
                <span className="text-xs font-medium text-foreground line-clamp-1">
                    {cleanDocumentTitle(source.title)}
                </span>
            </div>
            {source.snippet && (
                <p className="text-[11px] text-muted-foreground line-clamp-2 leading-relaxed">
                    {source.snippet}
                </p>
            )}
            <div className="text-[10px] text-muted-foreground/70">
                {isWeb && source.url && extractDomainFromUrl(source.url)}
                {!isWeb && source.pageNumber && `Page ${source.pageNumber}`}
            </div>
        </div>
    )
}

export function CitationTooltip({ sources, children }: CitationTooltipProps) {
    if (sources.length === 0) return <>{children}</>

    return (
        <Tooltip.Provider delayDuration={200}>
            <Tooltip.Root>
                <Tooltip.Trigger asChild>
                    {children}
                </Tooltip.Trigger>
                <Tooltip.Portal>
                    <Tooltip.Content
                        className={cn(
                            "max-w-xs p-3 rounded-lg shadow-xl z-50 border",
                            "bg-card border-border",
                            "animate-in fade-in-0 zoom-in-95"
                        )}
                        sideOffset={5}
                        side="top"
                    >
                        <div className={cn(
                            "space-y-0",
                            sources.length > 1 && "divide-y divide-border"
                        )}>
                            {sources.map((source, i) => (
                                <div key={i} className={cn(i > 0 && "pt-2 mt-2")}>
                                    <SourceRow source={source} />
                                </div>
                            ))}
                        </div>
                        <Tooltip.Arrow className="fill-card" />
                    </Tooltip.Content>
                </Tooltip.Portal>
            </Tooltip.Root>
        </Tooltip.Provider>
    )
}
