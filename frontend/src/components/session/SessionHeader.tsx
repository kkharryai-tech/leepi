/**
 * Session Header Component
 *
 * Header with breadcrumbs for session pages
 */

import { useRouter } from 'next/navigation'
import { Home, ChevronRight } from 'lucide-react'

interface SessionHeaderProps {
    type: 'chat' | 'research'
    title: string | null
    sessionId: string
}

export function SessionHeader({ type, title, sessionId }: SessionHeaderProps) {
    const router = useRouter()
    const agentName = type === 'chat' ? 'Chat Agent' : 'Research Agent'

    return (
        <div className="border-b border-border bg-background px-6 py-4">
            <div className="max-w-3xl mx-auto">
                {/* Breadcrumbs */}
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <button
                        onClick={() => router.push('/chat')}
                        className="hover:text-foreground transition flex items-center gap-1"
                    >
                        <Home className="w-4 h-4" />
                        Home
                    </button>
                    <ChevronRight className="w-4 h-4" />
                    <span>{agentName}</span>
                    <ChevronRight className="w-4 h-4" />
                    <span className="text-foreground font-medium truncate max-w-md">
                        {title || 'Untitled Session'}
                    </span>
                </div>
            </div>
        </div>
    )
}
