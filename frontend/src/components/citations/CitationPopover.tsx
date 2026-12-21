import { Globe, FileText } from 'lucide-react'
import { cleanDocumentTitle } from '@/lib/format-utils'
import { SourceAttribution } from '@/types/citations'

function extractDomain(url: string): string {
    try {
        const hostname = new URL(url).hostname
        const clean = hostname.replace(/^www\./, '')
        const parts = clean.split('.')
        if (parts.length >= 3) {
            return parts[parts.length - 2]
        }
        return parts[0]
    } catch {
        return url.slice(0, 15)
    }
}

export function SourceDetailRow({ source }: { source: SourceAttribution }) {
    const isWeb = source.type === 'web'

    return (
        <div className="p-3 space-y-1.5">
            <div className="flex items-center gap-2">
                {isWeb
                    ? <Globe className="h-3.5 w-3.5 text-primary shrink-0" />
                    : <FileText className="h-3.5 w-3.5 text-muted-foreground shrink-0" />}
                <span className="text-sm font-medium line-clamp-1">{cleanDocumentTitle(source.title)}</span>
                {isWeb && (
                    <span className="bg-primary/10 text-primary text-[9px] font-medium px-1.5 py-0.5 rounded-full shrink-0">
                        Web
                    </span>
                )}
            </div>
            {source.snippet && (
                <p className="text-xs text-muted-foreground line-clamp-2">{source.snippet}</p>
            )}
            <div className="text-[10px] text-muted-foreground">
                {isWeb && source.url && extractDomain(source.url)}
                {!isWeb && source.pageNumber && `Page ${source.pageNumber}`}
            </div>
        </div>
    )
}
