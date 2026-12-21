import { useMemo } from 'react'
import { SourceAttribution } from '@/types/citations'

interface ParsedCitation {
    index: number
    sourceIndex: number
    start: number
    end: number
}

export interface CitationGroup {
    citations: ParsedCitation[]
    start: number
    end: number
}

export interface UseCitationsReturn {
    citations: ParsedCitation[]
    groups: CitationGroup[]
    hasCitations: boolean
    citationCount: number
    /** Response text with out-of-bounds [N] citations stripped */
    cleanedText: string
}

/**
 * Strip out-of-bounds bracket citations like [22] when only 21 sources exist.
 * These appear as raw text if left in place.
 */
function cleanResponse(text: string, sourceCount: number): string {
    return text.replace(/\[(\d+)\]/g, (match, num) => {
        const n = parseInt(num, 10)
        if (n < 1 || n > sourceCount) return ''
        return match
    })
}

export function useCitations(
    responseText: string,
    sources: SourceAttribution[]
): UseCitationsReturn {
    // Pre-clean: remove out-of-bounds [N] citations so they don't show as raw text
    const cleanedText = useMemo(
        () => sources.length ? cleanResponse(responseText, sources.length) : responseText,
        [responseText, sources.length]
    )

    const citations = useMemo(() => {
        if (!cleanedText || !sources.length) return []

        const regex = /\[(\d+)\]/g
        const found: ParsedCitation[] = []
        let match

        while ((match = regex.exec(cleanedText)) !== null) {
            const citationNum = parseInt(match[1], 10)
            const sourceIndex = citationNum - 1

            if (sourceIndex >= 0 && sourceIndex < sources.length) {
                found.push({
                    index: citationNum,
                    sourceIndex,
                    start: match.index,
                    end: match.index + match[0].length
                })
            }
        }

        return found
    }, [cleanedText, sources])

    const groups = useMemo(() => {
        if (citations.length === 0) return []

        const result: CitationGroup[] = []
        let currentGroup: CitationGroup = {
            citations: [citations[0]],
            start: citations[0].start,
            end: citations[0].end
        }

        for (let i = 1; i < citations.length; i++) {
            const prev = citations[i - 1]
            const curr = citations[i]
            const textBetween = cleanedText.substring(prev.end, curr.start)

            if (textBetween.trim() === '') {
                currentGroup.citations.push(curr)
                currentGroup.end = curr.end
            } else {
                result.push(currentGroup)
                currentGroup = {
                    citations: [curr],
                    start: curr.start,
                    end: curr.end
                }
            }
        }

        result.push(currentGroup)
        return result
    }, [citations, cleanedText])

    return {
        citations,
        groups,
        hasCitations: citations.length > 0,
        cleanedText,
        citationCount: citations.length
    }
}

export type { ParsedCitation }
