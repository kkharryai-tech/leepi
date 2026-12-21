/**
 * AttachmentMenu — Unified sheet popover for the chat input.
 *
 * Two-section layout:
 * - **Add new**: Upload files, paste URL, connected apps
 * - **Use existing**: Select from library, toggle web search
 *
 * @example
 * ```tsx
 * <AttachmentMenu
 *   onFilesSelected={handleFiles}
 *   onUrlSubmitted={handleUrl}
 *   onOpenDocSelector={() => setDocSelectorOpen(true)}
 *   librarySourceCount={12}
 *   selectedSourceCount={3}
 *   webSearchEnabled={false}
 *   onToggleWebSearch={() => toggleWebSearch()}
 * />
 * ```
 */

'use client'

import { useState, useRef, useCallback, useEffect } from 'react'
import { Plus, Upload, Link, Library, ArrowLeft, Loader2, HardDrive } from 'lucide-react'
import { Popover, PopoverTrigger, PopoverContent } from '@/components/ui/popover'
import { cn } from '@/lib/utils'

/** Accepted file types — matches document-upload.tsx ACCEPTED_TYPES */
const ACCEPT_STRING = '.pdf,.txt,.md,.csv,.yaml,.yml,.html,.htm,.css,.json,.xml,.docx,.doc,.xlsx,.xls,.pptx,.ppt,.png,.jpg,.jpeg,.gif,.bmp,.tiff,.webp,.mp3,.wav,.m4a,.ogg,.flac,.mp4,.webm,.mov,.avi'

/** Connected app entry for the attachment menu. */
export interface ConnectedAppEntry {
    provider: string
    displayName: string
    connected: boolean
}

interface AttachmentMenuProps {
    /** Called with selected files from the native file picker */
    onFilesSelected: (files: File[]) => void
    /** Called when a URL is submitted for ingestion */
    onUrlSubmitted: (url: string) => void
    /** Opens the document selector modal (existing library) */
    onOpenDocSelector: () => void
    /** Disable the menu (e.g. while streaming) */
    disabled?: boolean
    /** Whether a URL is currently being ingested */
    urlLoading?: boolean
    /** Force the menu to open in a specific view (controlled by parent) */
    forceOpenView?: 'main' | 'url' | null
    /** Called after forceOpen has been handled, so parent can reset state */
    onForceOpenHandled?: () => void
    /** Connected apps that are active and available for browsing */
    connectedApps?: ConnectedAppEntry[]
    /** Called when a connected app is selected for file picking */
    onConnectorPicked?: (provider: string) => void
    /** Called to navigate to settings to connect more apps */
    onConnectMore?: () => void
    /** Total number of sources in the user's library */
    librarySourceCount?: number
    /** Number of currently selected/scoped document IDs */
    selectedSourceCount?: number
}

type MenuView = 'main' | 'url'

export function AttachmentMenu({
    onFilesSelected,
    onUrlSubmitted,
    onOpenDocSelector,
    disabled = false,
    urlLoading = false,
    forceOpenView,
    onForceOpenHandled,
    connectedApps = [],
    onConnectorPicked,
    onConnectMore,
    librarySourceCount = 0,
    selectedSourceCount = 0,
}: AttachmentMenuProps) {
    const [open, setOpen] = useState(false)
    const [view, setView] = useState<MenuView>('main')
    const [urlValue, setUrlValue] = useState('')
    const fileInputRef = useRef<HTMLInputElement>(null)

    // Allow parent to force-open the menu in a specific view
    useEffect(() => {
        if (forceOpenView) {
            setOpen(true)
            setView(forceOpenView)
            onForceOpenHandled?.()
        }
    }, [forceOpenView, onForceOpenHandled])

    const handleFileClick = useCallback(() => {
        fileInputRef.current?.click()
    }, [])

    const handleFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
        const files = Array.from(e.target.files || [])
        if (files.length > 0) {
            onFilesSelected(files)
            setOpen(false)
        }
        // Reset to allow re-selecting same file
        e.target.value = ''
    }, [onFilesSelected])

    const handleUrlSubmit = useCallback((e: React.FormEvent) => {
        e.preventDefault()
        const trimmed = urlValue.trim()
        if (!trimmed) return
        onUrlSubmitted(trimmed)
        setUrlValue('')
        setView('main')
        setOpen(false)
    }, [urlValue, onUrlSubmitted])

    const handleLibraryClick = useCallback(() => {
        onOpenDocSelector()
        setOpen(false)
    }, [onOpenDocSelector])

    const handleOpenChange = useCallback((nextOpen: boolean) => {
        setOpen(nextOpen)
        if (!nextOpen) {
            // Reset view when closing
            setView('main')
            setUrlValue('')
        }
    }, [])

    return (
        <>
            {/* Hidden file input */}
            <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ACCEPT_STRING}
                onChange={handleFileChange}
                className="hidden"
                aria-hidden="true"
            />

            <Popover open={open} onOpenChange={handleOpenChange}>
                <PopoverTrigger asChild>
                    <button
                        type="button"
                        disabled={disabled}
                        aria-label="Attach files or sources"
                        className={cn(
                            "relative p-2 rounded-xl text-muted-foreground hover:text-foreground",
                            "hover:bg-secondary transition-colors",
                            "disabled:opacity-50 disabled:cursor-not-allowed",
                            open && "bg-secondary text-foreground",
                            selectedSourceCount > 0 && "text-primary"
                        )}
                    >
                        <Plus className="w-5 h-5" />
                        {selectedSourceCount > 0 && (
                            <span className="absolute -top-1 -right-1 min-w-[16px] h-4 px-1 rounded-full bg-primary text-white text-[9px] font-bold flex items-center justify-center">
                                {selectedSourceCount}
                            </span>
                        )}
                    </button>
                </PopoverTrigger>

                <PopoverContent
                    side="top"
                    align="start"
                    sideOffset={8}
                    collisionPadding={16}
                    className="w-72 p-1.5 max-h-[var(--radix-popover-content-available-height)] overflow-y-auto"
                >
                    {view === 'main' ? (
                        <div>
                            {/* ── ADD NEW section ── */}
                            <div className="px-3 py-1.5">
                                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                                    Add new
                                </span>
                            </div>

                            <div className="space-y-0.5">
                                {/* Upload files */}
                                <button
                                    onClick={handleFileClick}
                                    className={cn(
                                        "w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm",
                                        "text-foreground hover:bg-secondary transition-colors text-left"
                                    )}
                                >
                                    <div className="p-1.5 rounded-lg bg-primary/10">
                                        <Upload className="w-4 h-4 text-primary" />
                                    </div>
                                    <div>
                                        <div className="font-medium">Upload files</div>
                                        <div className="text-xs text-muted-foreground">Documents, images, audio, video</div>
                                    </div>
                                </button>

                                {/* Paste URL */}
                                <button
                                    onClick={() => setView('url')}
                                    className={cn(
                                        "w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm",
                                        "text-foreground hover:bg-secondary transition-colors text-left"
                                    )}
                                >
                                    <div className="p-1.5 rounded-lg bg-lavender/10">
                                        <Link className="w-4 h-4 text-lavender" />
                                    </div>
                                    <div>
                                        <div className="font-medium">Paste URL</div>
                                        <div className="text-xs text-muted-foreground">Web page or YouTube link</div>
                                    </div>
                                </button>

                            </div>

                            {/* ── Divider ── */}
                            <div className="border-t border-border my-1.5" />

                            {/* ── USE EXISTING section ── */}
                            <div className="px-3 py-1.5">
                                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                                    Use existing
                                </span>
                            </div>

                            <div className="space-y-0.5">
                                {/* From your library */}
                                <button
                                    onClick={handleLibraryClick}
                                    className={cn(
                                        "w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm",
                                        "text-foreground hover:bg-secondary transition-colors text-left"
                                    )}
                                >
                                    <div className="p-1.5 rounded-lg bg-peach/10">
                                        <Library className="w-4 h-4 text-peach" />
                                    </div>
                                    <div className="flex-1 min-w-0">
                                        <div className="font-medium flex items-center gap-2">
                                            From your library
                                            {selectedSourceCount > 0 && (
                                                <span className="text-xs text-primary font-medium">
                                                    {selectedSourceCount} selected
                                                </span>
                                            )}
                                        </div>
                                        <div className="text-xs text-muted-foreground">
                                            {librarySourceCount} source{librarySourceCount !== 1 ? 's' : ''} available
                                        </div>
                                    </div>
                                </button>

                            </div>
                        </div>
                    ) : (
                        /* URL input view */
                        <div className="space-y-2 p-1.5">
                            <button
                                onClick={() => setView('main')}
                                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
                            >
                                <ArrowLeft className="w-3 h-3" />
                                Back
                            </button>
                            <form onSubmit={handleUrlSubmit} className="space-y-2">
                                <input
                                    type="url"
                                    value={urlValue}
                                    onChange={e => setUrlValue(e.target.value)}
                                    placeholder="Paste a URL or YouTube link"
                                    autoFocus
                                    disabled={urlLoading}
                                    className={cn(
                                        "w-full px-3 py-2 text-sm rounded-lg",
                                        "border border-border bg-background",
                                        "placeholder-muted-foreground",
                                        "focus:outline-none focus:ring-1 focus:ring-primary/50",
                                        "disabled:opacity-50"
                                    )}
                                />
                                <button
                                    type="submit"
                                    disabled={!urlValue.trim() || urlLoading}
                                    className={cn(
                                        "w-full px-3 py-2 text-sm font-medium rounded-lg transition-colors",
                                        "bg-primary text-primary-foreground hover:bg-primary/90",
                                        "disabled:opacity-50 disabled:cursor-not-allowed"
                                    )}
                                >
                                    {urlLoading ? (
                                        <span className="flex items-center justify-center gap-2">
                                            <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                            Ingesting...
                                        </span>
                                    ) : (
                                        'Add source'
                                    )}
                                </button>
                            </form>
                        </div>
                    )}
                </PopoverContent>
            </Popover>
        </>
    )
}
