/**
 * Q&A Pair Component
 *
 * Single question-answer pair with sources (Perplexity style)
 */

import { SourceAttribution } from '@/types/citations'
import { SourceCard } from './SourceCard'

interface QAPairProps {
    query: string
    response: string
    sources: SourceAttribution[]
    agentColor: string
    confidenceScore?: number | null
    tokensUsed?: number
}

export function QAPair({
    query,
    response,
    sources,
    agentColor,
    confidenceScore,
    tokensUsed,
}: QAPairProps) {
    return (
        <div className="border-b border-border py-8">
            {/* Query */}
            <div className="mb-6">
                <p className="text-base font-medium text-foreground">{query}</p>
            </div>

            {/* Response */}
            <div className="mb-6">
                <p className="text-base text-foreground leading-relaxed whitespace-pre-wrap">
                    {response}
                </p>
            </div>

            {/* Sources */}
            {sources.length > 0 && (
                <div className="mb-4">
                    <h4 className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-3">
                        Sources ({sources.length})
                    </h4>
                    <div className="grid grid-cols-1 gap-2">
                        {sources.map((source, idx) => (
                            <SourceCard
                                key={idx}
                                source={{ ...source, index: idx + 1 }}
                                agentColor={agentColor}
                            />
                        ))}
                    </div>
                </div>
            )}

            {/* Metadata */}
            <div className="flex items-center gap-4 text-xs text-muted-foreground">
                {confidenceScore !== null && confidenceScore !== undefined && (
                    <span>Confidence: {Math.round(confidenceScore * 100)}%</span>
                )}
                {tokensUsed !== undefined && <span>{tokensUsed} tokens</span>}
            </div>
        </div>
    )
}
