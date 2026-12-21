import Link from 'next/link'
import { Eye, BarChart3, Table, ListChecks, Clock, Lightbulb, AlertCircle, FileText, Hash } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import type { GalleryItemResponse } from '@/lib/workflow-api'

const SECTION_TYPE_ICONS: Record<string, React.ElementType> = {
    table: Table,
    chart_bar: BarChart3,
    chart_pie: BarChart3,
    chart_line: BarChart3,
    checklist: ListChecks,
    timeline: Clock,
    flashcard: Lightbulb,
    quiz: Lightbulb,
    alert: AlertCircle,
    metric: Hash,
    list: ListChecks,
    text: FileText,
    key_value: FileText,
    header: FileText,
    citation: FileText,
}

interface GalleryCardProps {
    item: GalleryItemResponse
}

export function GalleryCard({ item }: GalleryCardProps) {
    const uniqueTypes = item.sectionTypes.slice(0, 5)
    const timeAgo = item.createdAt
        ? formatDistanceToNow(new Date(item.createdAt), { addSuffix: true })
        : null

    return (
        <Link
            href={`/share/${item.shareToken}`}
            className="group block p-5 rounded-2xl border border-border bg-card shadow-sm
                transition-all duration-200 hover:border-primary hover-lift
                relative overflow-hidden"
        >
            {/* Accent bar */}
            <div className="absolute top-0 left-0 bottom-0 w-[3px] bg-primary/0
                group-hover:bg-primary transition-colors" />

            {/* Title */}
            <h3 className="text-sm font-semibold text-foreground line-clamp-2 mb-2 capitalize">
                {item.title.replace(/_/g, ' ')}
            </h3>

            {/* Section type icons */}
            <div className="flex items-center gap-1.5 mb-3">
                {uniqueTypes.map((type) => {
                    const Icon = SECTION_TYPE_ICONS[type] || FileText
                    return (
                        <span
                            key={type}
                            className="inline-flex items-center justify-center w-6 h-6 rounded-md
                                bg-muted text-muted-foreground"
                            title={type.replace(/_/g, ' ')}
                        >
                            <Icon className="w-3 h-3" />
                        </span>
                    )
                })}
            </div>

            {/* Footer */}
            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                <div className="flex items-center gap-3">
                    {item.vertical && (
                        <span className="px-2 py-0.5 rounded-full bg-primary/10 text-primary font-medium capitalize">
                            {item.vertical}
                        </span>
                    )}
                    <span className="flex items-center gap-1">
                        <Eye className="w-3 h-3" />
                        {item.accessCount}
                    </span>
                </div>
                <div className="flex items-center gap-2">
                    {item.creatorDisplayName && (
                        <span>{item.creatorDisplayName}</span>
                    )}
                    {timeAgo && <span>{timeAgo}</span>}
                </div>
            </div>
        </Link>
    )
}
