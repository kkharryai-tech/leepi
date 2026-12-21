/**
 * Source Card Component
 *
 * Displays a single source with type differentiation (web vs document)
 */

import { SourceAttribution } from '@/types/citations'

interface SourceCardProps {
    source: SourceAttribution & { index: number }
    agentColor: string
}

export function SourceCard({ source, agentColor }: SourceCardProps) {
    const isWeb = source.type === 'web'
    const icon = isWeb ? '🌐' : '📄'
    const domain = isWeb && source.url ? new URL(source.url).hostname : 'your document'

    return (
        <div className="border border-border p-3 hover:bg-muted transition cursor-pointer rounded-none">
            <div className="flex items-start gap-3">
                {/* Index Badge */}
                <div
                    className="flex-shrink-0 w-6 h-6 rounded-full flex items-center justify-center text-xs font-medium text-foreground"
                    style={{ backgroundColor: agentColor }}
                >
                    {source.index}
                </div>

                {/* Content */}
                <div className="flex-1 min-w-0">
                    {/* Type Icon + Domain */}
                    <div className="flex items-center gap-2 mb-1">
                        <span className="text-sm">{icon}</span>
                        <span className="text-xs text-muted-foreground truncate">{domain}</span>
                    </div>

                    {/* Title */}
                    <h4 className="text-sm font-medium text-foreground line-clamp-2 mb-1">
                        {source.title}
                    </h4>

                    {/* Snippet */}
                    {source.snippet && (
                        <p className="text-xs text-muted-foreground line-clamp-2">{source.snippet}</p>
                    )}

                </div>
            </div>
        </div>
    )
}
