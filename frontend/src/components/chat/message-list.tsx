/**
 * Message List - Modern Chat Experience
 *
 * Features:
 * - Spring physics animations for messages
 * - Stagger animation on load
 * - Smooth auto-scroll
 * - Animated typing indicator
 */

import { useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Message } from "@/types/chat"
import type { StudioSuggestion } from '@/lib/studio-suggestion-classifier'
import { MessageBubble } from "./message-bubble"
import { ScrollArea } from "@/components/ui/scroll-area"
import { ThinkingSkeleton } from "@/components/ui/ThinkingSkeleton"
import { cn } from "@/lib/utils"

interface MessageListProps {
    messages: Message[]
    isStreaming?: boolean
    /** ID of the message currently being streamed via WebSocket */
    streamingMessageId?: string | null
    /** Callback to open document upload/selector (forwarded to NoResultsCard) */
    onUploadDocuments?: () => void
    /** Callback to enable web search (forwarded to NoResultsCard) */
    onEnableWebSearch?: () => void
    /** Whether web search is currently enabled */
    webSearchEnabled?: boolean
    /** Callback to send a suggested question */
    onSendMessage?: (content: string) => void
    /** Whether the user has any documents in their knowledge base */
    hasDocuments?: boolean
    /** Studio suggestion to show below latest assistant message */
    studioSuggestion?: StudioSuggestion | null
    /** Currently selected document IDs (forwarded to pill) */
    selectedDocumentIds?: string[]
}

const messageVariants = {
    hidden: {
        opacity: 0,
        y: 8,
    },
    visible: {
        opacity: 1,
        y: 0,
        transition: {
            duration: 0.15,
            ease: "easeOut" as const,
        },
    },
    exit: {
        opacity: 0,
        transition: {
            duration: 0.1,
        },
    },
}

export function MessageList({
    messages, isStreaming, streamingMessageId,
    onUploadDocuments, onEnableWebSearch, webSearchEnabled, onSendMessage,
    hasDocuments, studioSuggestion, selectedDocumentIds,
}: MessageListProps) {
    const scrollRef = useRef<HTMLDivElement>(null)
    const containerRef = useRef<HTMLDivElement>(null)

    useEffect(() => {
        if (scrollRef.current) {
            scrollRef.current.scrollIntoView({ behavior: 'smooth', block: 'end' })
        }
    }, [messages, isStreaming])

    // Show skeleton only when streaming hasn't produced content yet.
    // Once the first token arrives (streamingMessageId set + content non-empty),
    // the message bubble renders progressively and the skeleton hides.
    const lastMsg = messages[messages.length - 1]
    const showSkeleton = isStreaming && (
        !streamingMessageId || // REST path — no WS message ID, show skeleton
        !lastMsg || // No messages at all
        (lastMsg.id === streamingMessageId && lastMsg.content === '') // WS path — waiting for first token
    )

    return (
        <ScrollArea className="h-full">
            <div ref={containerRef} className="px-3 py-3 sm:p-6 max-w-4xl mx-auto">
                <AnimatePresence>
                    {messages.map((message, index) => (
                        <motion.div
                            key={message.id}
                            variants={messageVariants}
                            initial="hidden"
                            animate="visible"
                            exit="exit"
                        >
                            <MessageBubble
                                message={message}
                                isLatest={index === messages.length - 1}
                                onUploadDocuments={onUploadDocuments}
                                onEnableWebSearch={onEnableWebSearch}
                                webSearchEnabled={webSearchEnabled}
                                onSendMessage={onSendMessage}
                                hasDocuments={hasDocuments}
                                studioSuggestion={index === messages.length - 1 ? studioSuggestion : undefined}
                                selectedDocumentIds={selectedDocumentIds}
                                className={cn(`stagger-${Math.min(index + 1, 8)}`)}
                            />
                        </motion.div>
                    ))}
                </AnimatePresence>

                {/* Thinking Indicator — hidden once tokens start streaming */}
                <AnimatePresence>
                    {showSkeleton && (
                        <motion.div
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -10 }}
                            className="flex justify-start mb-4"
                        >
                            <ThinkingSkeleton />
                        </motion.div>
                    )}
                </AnimatePresence>

                <div ref={scrollRef} className="h-1" />
            </div>
        </ScrollArea>
    )
}
