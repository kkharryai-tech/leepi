/**
 * Recent Sessions List Component
 *
 * Displays merged list of recent Chat + Research sessions
 */

import { useRouter } from 'next/navigation'
import { MessageSquare, Search } from 'lucide-react'
import { UnifiedSession } from '@/types/unified-sessions'

interface RecentSessionsListProps {
    sessions: UnifiedSession[]
}

export function RecentSessionsList({ sessions }: RecentSessionsListProps) {
    const router = useRouter()

    if (sessions.length === 0) {
        return null
    }

    return (
        <div>
            <h2 className="text-sm font-medium text-muted-foreground mb-4 uppercase tracking-wide">
                Recent Sessions
            </h2>
            <div className="space-y-2">
                {sessions.map((session) => {
                    const Icon = session.type === 'chat' ? MessageSquare : Search
                    const color = session.type === 'chat' ? '#0066FF' : '#8B5CF6'
                    const route = `/${session.type}/sessions/${session.id}`

                    return (
                        <div
                            key={session.id}
                            className="flex items-center gap-3 px-4 py-3 border border-border hover:bg-muted transition cursor-pointer"
                            onClick={() => router.push(route)}
                        >
                            {/* Type Badge */}
                            <div
                                className="flex-shrink-0 w-6 h-6 rounded-full flex items-center justify-center"
                                style={{ backgroundColor: color }}
                            >
                                <Icon className="w-3 h-3 text-foreground" />
                            </div>

                            {/* Session Info */}
                            <div className="flex-1 min-w-0">
                                <p className="text-sm font-medium text-foreground truncate">
                                    {session.title || 'Untitled Session'}
                                </p>
                                <p className="text-xs text-muted-foreground">
                                    {new Date(session.updatedAt || session.createdAt).toLocaleDateString()} · {session.messageCount} messages
                                </p>
                            </div>
                        </div>
                    )
                })}
            </div>
        </div>
    )
}
