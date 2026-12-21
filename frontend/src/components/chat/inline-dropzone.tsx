/**
 * InlineDropzone — Wraps any area to accept drag-and-drop file uploads.
 *
 * Shows a visual overlay when files are dragged over the wrapped area.
 * Designed to be used around the chat content area so users can drop
 * files anywhere to attach them.
 *
 * Uses react-dropzone under the hood, reusing the same accepted types
 * as the document upload page.
 *
 * @example
 * ```tsx
 * <InlineDropzone onDrop={handleFiles}>
 *   <ChatContent />
 * </InlineDropzone>
 * ```
 */

'use client'

import { useCallback, type ReactNode } from 'react'
import { useDropzone, type FileRejection } from 'react-dropzone'
import { Upload } from 'lucide-react'
import { cn } from '@/lib/utils'
import { toast } from 'sonner'

const ACCEPTED_TYPES: Record<string, string[]> = {
    'application/pdf': ['.pdf'],
    'text/plain': ['.txt', '.md', '.csv', '.yaml', '.yml'],
    'text/html': ['.html', '.htm'],
    'text/css': ['.css'],
    'application/json': ['.json'],
    'application/xml': ['.xml'],
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
    'application/msword': ['.doc'],
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
    'application/vnd.ms-excel': ['.xls'],
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': ['.pptx'],
    'application/vnd.ms-powerpoint': ['.ppt'],
    'image/png': ['.png'],
    'image/jpeg': ['.jpg', '.jpeg'],
    'image/gif': ['.gif'],
    'image/bmp': ['.bmp'],
    'image/tiff': ['.tiff'],
    'image/webp': ['.webp'],
    'audio/mpeg': ['.mp3'],
    'audio/wav': ['.wav'],
    'audio/x-wav': ['.wav'],
    'audio/mp4': ['.m4a'],
    'audio/ogg': ['.ogg'],
    'audio/flac': ['.flac'],
    'video/mp4': ['.mp4'],
    'video/webm': ['.webm'],
    'video/quicktime': ['.mov'],
    'video/x-msvideo': ['.avi'],
}

interface InlineDropzoneProps {
    /** Called with accepted files */
    onDrop: (files: File[]) => void
    /** Maximum file size in bytes (default: 10MB) */
    maxSize?: number
    /** Maximum number of files (default: 5) */
    maxFiles?: number
    /** Disable dropzone (e.g. while streaming) */
    disabled?: boolean
    /** Child content to wrap */
    children: ReactNode
}

export function InlineDropzone({
    onDrop,
    maxSize = 50 * 1024 * 1024,
    maxFiles = 5,
    disabled = false,
    children,
}: InlineDropzoneProps) {
    const handleDrop = useCallback((accepted: File[], rejections: FileRejection[]) => {
        if (accepted.length > 0) {
            onDrop(accepted)
        }
        rejections.forEach(r => {
            const codes = r.errors.map(e => e.code)
            if (codes.includes('file-too-large')) {
                toast.error(`"${r.file.name}" is too large`)
            } else if (codes.includes('file-invalid-type')) {
                toast.error(`"${r.file.name}" — unsupported file type`)
            }
        })
    }, [onDrop])

    const { getRootProps, isDragActive, isDragReject } = useDropzone({
        onDrop: handleDrop,
        accept: ACCEPTED_TYPES,
        maxSize,
        maxFiles,
        disabled,
        noClick: true,       // Don't open file picker on click (chat area is interactive)
        noKeyboard: true,    // Don't interfere with chat keyboard shortcuts
    })

    return (
        // LAYOUT: flex-1 fills remaining space in parent flex-col (after action bar + filter chip).
        // flex flex-col so children can use flex-1. min-h-0 overrides CSS default min-height:auto
        // which prevents flex items from shrinking below content size.
        // "relative" needed for the drag overlay's absolute positioning.
        <div {...getRootProps()} className="relative flex-1 flex flex-col min-h-0">
            {children}

            {/* Drag overlay — only visible when dragging files over */}
            {isDragActive && (
                <div
                    className={cn(
                        "absolute inset-0 z-50 flex items-center justify-center",
                        "glass",
                        "border-2 border-dashed rounded-xl",
                        "transition-all duration-200",
                        isDragReject
                            ? "border-destructive"
                            : "border-primary/50"
                    )}
                >
                    <div className="flex flex-col items-center gap-3 pointer-events-none">
                        <div className={cn(
                            "p-4 rounded-full",
                            isDragReject ? "bg-destructive/10" : "bg-primary/10"
                        )}>
                            <Upload className={cn(
                                "w-12 h-12",
                                isDragReject ? "text-destructive" : "text-primary"
                            )} />
                        </div>
                        <p className={cn(
                            "text-base font-medium font-display",
                            isDragReject ? "text-destructive" : "text-foreground"
                        )}>
                            {isDragReject ? 'Unsupported file type' : 'Drop files, audio, or video to attach'}
                        </p>
                    </div>
                </div>
            )}
        </div>
    )
}
