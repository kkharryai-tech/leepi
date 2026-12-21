import { useCitations } from './useCitations'
import { CitationTooltip } from './CitationTooltip'
import { cn } from '@/lib/utils'
import { cleanDocumentTitle } from '@/lib/format-utils'
import { SourceAttribution } from '@/types/citations'

function truncate(text: string, max: number): string {
    if (text.length <= max) return text
    return text.slice(0, max - 1) + '…'
}

interface ResponseWithCitationsProps {
    response: string
    sources: SourceAttribution[]
    onCitationClick?: (sourceIndex: number) => void
    className?: string
}

export function ResponseWithCitations({
    response,
    sources,
    className = ''
}: ResponseWithCitationsProps) {
    const { groups, cleanedText } = useCitations(response, sources)

    if (groups.length === 0) {
        return (
            <div className={cn("prose prose-sm dark:prose-invert max-w-none whitespace-pre-wrap", className)}>
                {cleanedText}
            </div>
        )
    }

    const parts: React.ReactNode[] = []
    let lastEnd = 0

    groups.forEach((group, idx) => {
        if (group.start > lastEnd) {
            const textBefore = cleanedText.substring(lastEnd, group.start)
            if (textBefore) {
                parts.push(<span key={`text-${idx}`}>{textBefore}</span>)
            }
        }

        const groupSources = group.citations.map(c => sources[c.sourceIndex])
        const displayTitle = groupSources.length === 1
            ? truncate(cleanDocumentTitle(groupSources[0].title), 9)
            : `${truncate(cleanDocumentTitle(groupSources[0].title), 7)} +${groupSources.length - 1}`

        parts.push(
            <CitationTooltip key={`cite-${idx}`} sources={groupSources}>
                <span
                    className={cn(
                        "text-[11px] font-medium text-primary cursor-pointer inline-flex items-center",
                        "bg-primary/10 rounded px-1.5 py-0.5 mx-0.5",
                        "hover:bg-primary/20 transition-colors"
                    )}
                    role="button"
                    tabIndex={0}
                    aria-label={`Source: ${groupSources[0].title}`}
                >
                    {displayTitle}
                </span>
            </CitationTooltip>
        )

        lastEnd = group.end
    })

    if (lastEnd < cleanedText.length) {
        const textAfter = cleanedText.substring(lastEnd)
        if (textAfter) {
            parts.push(<span key="text-end">{textAfter}</span>)
        }
    }

    return (
        <div className={cn("prose prose-sm dark:prose-invert max-w-none whitespace-pre-wrap", className)}>
            {parts}
        </div>
    )
}
