/**
 * Chat Sessions Panel — Previous chat sessions list
 *
 * Displays chat history in a vertically scrollable list.
 * Always visible on desktop (lg+), dropdown on mobile.
 */

import { useState } from 'react'
import { Loader2, ChevronDown, ChevronUp } from 'lucide-react'
import { cn } from '@/lib/utils'
import { ScrollArea } from '@/components/ui/scroll-area'
import { EmptyStateIllustration } from '@/components/ui/empty-state-illustration'
import type { Session } from '@/types/chat'

const INITIAL_SHOW_COUNT = 10

interface ChatSessionsPanelProps {
    sessions: Session[]
    currentSessionId: string | null
    isLoading: boolean
    onSelectSession: (sessionId: string) => void
    className?: string
}

function formatRelativeTime(dateString: string): string {
    const diffMs = Date.now() - new Date(dateString).getTime()
    const mins = Math.floor(diffMs / 60000)
    if (mins < 1) return 'Just now'
    if (mins < 60) return `${mins}m ago`
    const hrs = Math.floor(diffMs / 3600000)
    if (hrs < 24) return `${hrs}h ago`
    const days = Math.floor(diffMs / 86400000)
    if (days < 7) return `${days}d ago`
    return new Date(dateString).toLocaleDateString()
}

export function ChatSessionsPanel({
    sessions,
    currentSessionId,
    isLoading,
    onSelectSession,
    className,
}: ChatSessionsPanelProps) {
    const [showAll, setShowAll] = useState(false)

    const visibleSessions = showAll ? sessions : sessions.slice(0, INITIAL_SHOW_COUNT)
    const hiddenCount = sessions.length - INITIAL_SHOW_COUNT

    return (
        <aside className={cn("flex flex-col h-full", className)}>
            {/* Header */}
            <div className="px-4 py-3 border-b border-border">
                <div className="flex items-center justify-between">
                    <h2 className="font-semibold text-foreground text-sm">History</h2>
                    <span className="text-xs text-muted-foreground">{sessions.length}</span>
                </div>
            </div>

            {/* Sessions list */}
            <ScrollArea className="flex-1">
                <div className="p-3 space-y-1">
                    {isLoading ? (
                        <div className="flex items-center justify-center py-8">
                            <Loader2 className="w-5 h-5 text-muted-foreground animate-spin" />
                        </div>
                    ) : sessions.length === 0 ? (
                        <div className="text-center py-8">
                            <EmptyStateIllustration variant="chat" className="mb-2" />
                            <p className="text-sm text-muted-foreground">
                                No conversations yet
                            </p>
                            <p className="text-xs text-muted-foreground mt-1">
                                Start a new chat to begin
                            </p>
                        </div>
                    ) : (
                        <>
                            {visibleSessions.map((session) => (
                                <button
                                    key={session.id}
                                    onClick={() => onSelectSession(session.id)}
                                    className={cn(
                                        "w-full text-left px-3 py-2.5 rounded-lg text-sm transition-colors",
                                        currentSessionId === session.id
                                            ? "bg-primary/10 text-foreground border border-primary/30"
                                            : "text-foreground/80 hover:bg-secondary/50 border border-transparent"
                                    )}
                                >
                                    <p className="font-medium truncate">
                                        {session.title || 'Untitled Chat'}
                                    </p>
                                    <p className="text-xs text-muted-foreground mt-0.5">
                                        {formatRelativeTime(session.updatedAt || session.createdAt)}
                                    </p>
                                </button>
                            ))}
                            {hiddenCount > 0 && (
                                <button
                                    onClick={() => setShowAll(!showAll)}
                                    className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg text-xs text-muted-foreground hover:text-foreground hover:bg-secondary/50 transition-colors mt-1"
                                >
                                    {showAll ? (
                                        <>
                                            <ChevronUp className="w-3.5 h-3.5" />
                                            Show less
                                        </>
                                    ) : (
                                        <>
                                            <ChevronDown className="w-3.5 h-3.5" />
                                            Show {hiddenCount} more
                                        </>
                                    )}
                                </button>
                            )}
                        </>
                    )}
                </div>
            </ScrollArea>
        </aside>
    )
}
