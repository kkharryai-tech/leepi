'use client'

/**
 * Public chat share page.
 * Displays a shared chat session (messages + citations) without authentication.
 * Fetches data via public endpoint GET /api/v1/chat/shared/{token}.
 */

import { useEffect, useState } from 'react'
import { useParams } from 'next/navigation'
import { MessageCircle, User, Bot } from 'lucide-react'

interface SharedChatMessage {
    role: string
    content: string
    citations: Record<string, any>[]
    suggestedQuestions: string[]
    createdAt: string | null
}

interface SharedChatSession {
    title: string | null
    messages: SharedChatMessage[]
    messageCount: number
    createdAt: string | null
    shareToken: string
}

export default function SharedChatPage() {
    const params = useParams<{ token: string }>()
    const [data, setData] = useState<SharedChatSession | null>(null)
    const [isLoading, setIsLoading] = useState(true)
    const [error, setError] = useState<{ status: number; message: string } | null>(null)

    useEffect(() => {
        if (!params.token) return

        const load = async () => {
            try {
                const response = await fetch(`/api/v1/chat/shared/${params.token}`)
                if (!response.ok) {
                    throw new Error(`${response.status}`)
                }
                const result = await response.json()
                setData(result)
            } catch (err: any) {
                const status = err?.message?.includes('410') ? 410
                    : err?.message?.includes('404') ? 404
                    : 500
                const message = status === 410
                    ? 'This share link has expired.'
                    : status === 404
                    ? 'Share link not found or has been revoked.'
                    : 'Failed to load shared chat.'
                setError({ status, message })
            } finally {
                setIsLoading(false)
            }
        }
        load()
    }, [params.token])

    // Loading skeleton
    if (isLoading) {
        return (
            <div className="space-y-4">
                <div className="h-8 w-48 bg-muted rounded animate-pulse" />
                {Array.from({ length: 4 }).map((_, i) => (
                    <div key={i} className={`flex ${i % 2 === 0 ? 'justify-end' : 'justify-start'}`}>
                        <div className="h-16 w-3/4 bg-muted rounded-xl animate-pulse" />
                    </div>
                ))}
            </div>
        )
    }

    // Error states
    if (error) {
        return (
            <div className="py-20 text-center space-y-4">
                <div className="text-4xl font-bold text-muted-foreground">{error.status}</div>
                <p className="text-sm text-muted-foreground">{error.message}</p>
                <a href="https://leepi.ai" className="text-sm text-primary hover:underline">
                    Go to Leepi.ai
                </a>
            </div>
        )
    }

    if (!data) return null

    return (
        <div className="space-y-6">
            {/* Title */}
            <div>
                <h1 className="text-xl font-bold text-foreground flex items-center gap-2">
                    <MessageCircle size={20} className="text-primary" />
                    {data.title || 'Shared Chat'}
                </h1>
                <p className="text-sm text-muted-foreground mt-1">
                    {data.messageCount} messages
                    {data.createdAt ? ` \u00B7 ${new Date(data.createdAt).toLocaleDateString()}` : ''}
                </p>
            </div>

            {/* Messages */}
            <div className="space-y-4">
                {data.messages.map((msg, idx) => (
                    <ChatBubble key={idx} message={msg} />
                ))}
            </div>

            {data.messages.length === 0 && (
                <p className="text-sm text-muted-foreground text-center py-8">
                    No messages in this shared chat.
                </p>
            )}

            {/* Powered by */}
            <div className="pt-6 text-center">
                <a
                    href="https://leepi.ai"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-xs text-muted-foreground hover:text-primary transition-colors"
                >
                    Generated with <span className="font-medium text-primary">leepi.ai</span> — AI for all your knowledge sources
                </a>
            </div>
        </div>
    )
}

/** Read-only chat message bubble for shared view. */
function ChatBubble({ message }: { message: SharedChatMessage }) {
    const isUser = message.role === 'user'

    return (
        <div className={`flex gap-3 ${isUser ? 'flex-row-reverse' : ''}`}>
            {/* Avatar */}
            <div className={`flex-shrink-0 w-8 h-8 rounded-full flex items-center justify-center ${
                isUser ? 'bg-primary/10' : 'bg-muted'
            }`}>
                {isUser ? <User size={14} className="text-primary" /> : <Bot size={14} className="text-muted-foreground" />}
            </div>

            {/* Content */}
            <div className={`max-w-[80%] rounded-2xl px-4 py-3 ${
                isUser
                    ? 'bg-primary text-primary-foreground rounded-tr-md'
                    : 'bg-muted text-foreground rounded-tl-md'
            }`}>
                <p className="text-sm whitespace-pre-wrap">{message.content}</p>

                {/* Citations */}
                {message.citations && message.citations.length > 0 && (
                    <div className="mt-2 pt-2 border-t border-border/30 space-y-1">
                        {message.citations.map((c: any, i: number) => (
                            <div key={i} className="text-xs opacity-70">
                                [{c.index || i + 1}] {c.document_title || c.documentTitle || 'Source'}
                                {c.text ? `: "${c.text.slice(0, 100)}${c.text.length > 100 ? '...' : ''}"` : ''}
                            </div>
                        ))}
                    </div>
                )}

                {/* Timestamp */}
                {message.createdAt && (
                    <div className="mt-1 text-[10px] opacity-50">
                        {new Date(message.createdAt).toLocaleTimeString()}
                    </div>
                )}
            </div>
        </div>
    )
}
