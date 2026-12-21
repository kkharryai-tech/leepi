/**
 * AttachmentChips — Renders attached files/URLs as removable pill chips.
 *
 * Shows above the chat input to indicate attached sources.
 * Each chip has a type-specific icon, name, and remove button.
 * Colors align with the Leepi brand system:
 * - File: primary orange
 * - URL: lavender
 * - YouTube: peach
 *
 * @example
 * ```tsx
 * <AttachmentChips attachments={attachments} onRemove={removeAttachment} />
 * ```
 */

'use client'

import { FileText, Link, Youtube, X, Loader2, Music, Video, Check, AlertCircle } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { Attachment, AttachmentType } from '@/hooks/use-file-attachment'

interface AttachmentChipsProps {
    /** List of current attachments */
    attachments: Attachment[]
    /** Called with attachment id to remove */
    onRemove: (id: string) => void
}

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.m4a', '.ogg', '.flac']
const VIDEO_EXTENSIONS = ['.mp4', '.webm', '.mov', '.avi', '.mkv']

function getMediaType(name: string): 'audio' | 'video' | null {
    const ext = '.' + (name.split('.').pop()?.toLowerCase() ?? '')
    if (AUDIO_EXTENSIONS.includes(ext)) return 'audio'
    if (VIDEO_EXTENSIONS.includes(ext)) return 'video'
    return null
}

const TYPE_CONFIG: Record<AttachmentType, {
    icon: typeof FileText
    bgClass: string
    iconClass: string
    testId: string
}> = {
    file: {
        icon: FileText,
        bgClass: 'bg-primary/10 border-primary/20',
        iconClass: 'text-primary',
        testId: 'attachment-icon-file',
    },
    url: {
        icon: Link,
        bgClass: 'bg-lavender/10 border-lavender/20',
        iconClass: 'text-lavender',
        testId: 'attachment-icon-url',
    },
    youtube: {
        icon: Youtube,
        bgClass: 'bg-peach/10 border-peach/20',
        iconClass: 'text-peach',
        testId: 'attachment-icon-youtube',
    },
}

const MEDIA_CONFIG = {
    audio: {
        icon: Music,
        bgClass: 'bg-green-500/10 border-green-500/20',
        iconClass: 'text-green-500',
        testId: 'attachment-icon-audio',
    },
    video: {
        icon: Video,
        bgClass: 'bg-blue-500/10 border-blue-500/20',
        iconClass: 'text-blue-500',
        testId: 'attachment-icon-video',
    },
}

export function AttachmentChips({ attachments, onRemove }: AttachmentChipsProps) {
    if (attachments.length === 0) return null

    return (
        <div className="flex flex-wrap gap-1.5 px-1">
            {attachments.map(att => {
                const mediaType = att.type === 'file' ? getMediaType(att.name) : null
                const config = mediaType ? MEDIA_CONFIG[mediaType] : TYPE_CONFIG[att.type]
                const Icon = config.icon

                const isError = att.status === 'error'

                return (
                    <div
                        key={att.id}
                        title={isError && att.errorMessage ? att.errorMessage : undefined}
                        className={cn(
                            "inline-flex items-center gap-1.5 pl-2 pr-1 py-1 rounded-lg",
                            "border text-xs font-medium max-w-[200px]",
                            "transition-all duration-150",
                            isError ? 'bg-red-500/10 border-red-500/20' : config.bgClass
                        )}
                    >
                        {/* Type icon */}
                        <Icon
                            className={cn("w-3 h-3 shrink-0", config.iconClass)}
                            data-testid={config.testId}
                        />

                        {/* Media type label + name (truncated) */}
                        {mediaType && (
                            <span className={cn("text-[10px] font-semibold uppercase shrink-0", config.iconClass)}>
                                {mediaType}
                            </span>
                        )}
                        <span className="truncate text-foreground">
                            {att.name}
                        </span>

                        {/* Status indicator */}
                        {att.status === 'uploading' && (
                            <Loader2
                                className="w-3 h-3 animate-spin text-muted-foreground shrink-0"
                                data-testid="attachment-status-uploading"
                            />
                        )}
                        {att.status === 'processing' && (
                            <Loader2
                                className="w-3 h-3 animate-spin text-primary shrink-0"
                                data-testid="attachment-status-processing"
                            />
                        )}
                        {att.status === 'ready' && (
                            <Check
                                className="w-3 h-3 text-green-500 shrink-0"
                                data-testid="attachment-status-ready"
                            />
                        )}
                        {att.status === 'error' && (
                            <AlertCircle
                                className="w-3 h-3 text-red-500 shrink-0"
                                data-testid="attachment-status-error"
                            />
                        )}

                        {/* Remove button */}
                        <button
                            type="button"
                            onClick={() => onRemove(att.id)}
                            aria-label={`Remove ${att.name}`}
                            className={cn(
                                "p-0.5 rounded hover:bg-foreground/10 transition-colors shrink-0",
                                "text-muted-foreground hover:text-foreground"
                            )}
                        >
                            <X className="w-3 h-3" />
                        </button>
                    </div>
                )
            })}
        </div>
    )
}
