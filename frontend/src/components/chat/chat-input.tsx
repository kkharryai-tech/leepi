/**
 * ChatInput — Unified input component for Chat and Studio.
 *
 * `variant='chat'` (default): Multi-line textarea, glassmorphism glow,
 * icon-only send button, keyboard hints, helper footer.
 *
 * `variant='studio'`: Single-line input, rotating placeholder, text submit
 * button with ShortcutTooltip, global Cmd+Enter hotkey. No hints or footer.
 *
 * Both variants: `disabled` controls submit button + attachment menu + Enter guard.
 * The input element itself is NEVER disabled — users can always type.
 */

import { useState, useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Send, Sparkles, Loader2 } from 'lucide-react'
import { cn } from "@/lib/utils"
import { AttachmentMenu } from './attachment-menu'
import { WebSearchToggle } from './web-search-toggle'
import { AttachmentChips } from './attachment-chips'
import { useRotatingPlaceholder } from '@/hooks/use-rotating-placeholder'
import { useHotkey } from '@/hooks/use-hotkey'
import { ShortcutTooltip } from '@/components/ui/shortcut-tooltip'
import type { Attachment } from '@/hooks/use-file-attachment'

export interface ChatInputProps {
    /** Current input value */
    value: string
    /** Input change handler */
    onChange: (value: string) => void
    /** Send message handler */
    onSend: (message: string) => void
    /** Disable sending (e.g. while streaming/generating). Input stays editable. */
    disabled?: boolean
    /** Placeholder text (chat variant only; studio uses rotating placeholders) */
    placeholder?: string
    /** Attachment props — omit to disable attachment UI */
    attachmentProps?: {
        attachments: Attachment[]
        onFilesSelected: (files: File[]) => void
        onUrlSubmitted: (url: string) => void
        onRemoveAttachment: (id: string) => void
        onOpenDocSelector: () => void
        urlLoading?: boolean
        forceOpenView?: 'main' | 'url' | null
        onForceOpenHandled?: () => void
        librarySourceCount?: number
        selectedSourceCount?: number
    }
    /** Web search toggle — visible after first document upload (progressive disclosure) */
    webSearchEnabled?: boolean
    onToggleWebSearch?: () => void
    /** Whether user has uploaded documents (hides toggle until true) */
    hasDocuments?: boolean
    /** Called on first web search enable (for toast notification) */
    onFirstWebSearchEnable?: () => void
    /** Optional content rendered inside the container, above the input row */
    topSlot?: React.ReactNode
    /** Visual variant: 'chat' (default) or 'studio' */
    variant?: 'chat' | 'studio'
    /** Submit button label (studio variant). Default: "Generate & Run" */
    submitButtonText?: string
    /** Submit button label when disabled (studio variant). Default: "Generating..." */
    submitButtonLoadingText?: string
}

export function ChatInput({
    value,
    onChange,
    onSend,
    disabled,
    placeholder = "Type a message...",
    attachmentProps,
    webSearchEnabled,
    onToggleWebSearch,
    hasDocuments,
    onFirstWebSearchEnable,
    topSlot,
    variant = 'chat',
    submitButtonText = 'Generate & Run',
    submitButtonLoadingText = 'Generating...',
}: ChatInputProps) {
    const isStudio = variant === 'studio'
    const [isFocused, setIsFocused] = useState(false)
    const textareaRef = useRef<HTMLTextAreaElement>(null)
    const inputRef = useRef<HTMLInputElement>(null)

    const rotatingPlaceholder = useRotatingPlaceholder(isStudio)

    const handleSubmit = (e?: React.FormEvent) => {
        e?.preventDefault()
        if (!value.trim() || disabled) return
        onSend(value)
    }

    // Global Cmd+Enter shortcut (studio only)
    useHotkey('mod+enter', () => handleSubmit(), isStudio && !disabled)

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault()
            handleSubmit()
        }
    }

    // Auto-resize textarea (chat variant only)
    useEffect(() => {
        if (!isStudio && textareaRef.current) {
            textareaRef.current.style.height = 'auto'
            textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`
        }
    }, [value, isStudio])

    const hasAttachments = attachmentProps && attachmentProps.attachments.length > 0

    /* ── Studio variant ─────────────────────────────────────── */
    if (isStudio) {
        return (
            <form onSubmit={handleSubmit} className="relative max-w-3xl mx-auto" role="form">
                <div
                    className={cn(
                        "relative rounded-xl",
                        "bg-card/80 backdrop-blur-sm border border-foreground/20",
                        "shadow-md shadow-black/5",
                        "transition-all duration-200",
                        isFocused && "border-primary/50",
                        disabled && "opacity-60"
                    )}
                >
                    {topSlot}

                    {hasAttachments && (
                        <div className="px-3 pt-2.5 pb-0">
                            <AttachmentChips
                                attachments={attachmentProps.attachments}
                                onRemove={attachmentProps.onRemoveAttachment}
                            />
                        </div>
                    )}

                    <div className="flex items-center gap-2 px-2 py-1.5">
                        {attachmentProps ? (
                            <AttachmentMenu
                                onFilesSelected={attachmentProps.onFilesSelected}
                                onUrlSubmitted={attachmentProps.onUrlSubmitted}
                                onOpenDocSelector={attachmentProps.onOpenDocSelector}
                                disabled={disabled}
                                urlLoading={attachmentProps.urlLoading}
                                forceOpenView={attachmentProps.forceOpenView}
                                onForceOpenHandled={attachmentProps.onForceOpenHandled}
                                librarySourceCount={attachmentProps.librarySourceCount}
                                selectedSourceCount={attachmentProps.selectedSourceCount}
                            />
                        ) : null}

                        {/* Web search toggle — always visible */}
                        {onToggleWebSearch !== undefined && (
                            <WebSearchToggle
                                enabled={webSearchEnabled ?? false}
                                onToggle={onToggleWebSearch}
                                disabled={disabled}
                            />
                        )}

                        {/* Single-line input with rotating placeholder overlay */}
                        <div className="flex-1 min-w-0 relative">
                            <input
                                ref={inputRef}
                                type="text"
                                value={value}
                                onChange={(e) => onChange(e.target.value)}
                                onKeyDown={handleKeyDown}
                                onFocus={() => setIsFocused(true)}
                                onBlur={() => setIsFocused(false)}
                                className={cn(
                                    "w-full bg-transparent text-foreground",
                                    "text-base md:text-sm outline-none py-2 px-1",
                                )}
                                aria-label="Studio prompt input"
                                data-testid="ai-prompt-input"
                            />
                            {/* Rotating placeholder overlay — hidden when user has typed */}
                            {!value && (
                                <span
                                    className="absolute inset-0 flex items-center px-1 text-sm text-muted-foreground pointer-events-none"
                                    data-testid="rotating-placeholder"
                                >
                                    {rotatingPlaceholder}
                                </span>
                            )}
                        </div>

                        {/* Text submit button with shortcut tooltip */}
                        <ShortcutTooltip shortcut="mod+enter" label={submitButtonText}>
                            <button
                                type="submit"
                                disabled={!value.trim() || disabled}
                                className={cn(
                                    "px-4 py-1.5 rounded-lg text-sm font-medium transition-all whitespace-nowrap",
                                    value.trim() && !disabled
                                        ? "bg-primary text-primary-foreground hover:bg-primary/90"
                                        : "bg-secondary text-muted-foreground cursor-not-allowed"
                                )}
                                aria-label={disabled ? submitButtonLoadingText : submitButtonText}
                                data-testid="ai-generate-button"
                            >
                                {disabled ? (
                                    <span className="flex items-center gap-1.5">
                                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                        {submitButtonLoadingText}
                                    </span>
                                ) : (
                                    submitButtonText
                                )}
                            </button>
                        </ShortcutTooltip>
                    </div>
                </div>
            </form>
        )
    }

    /* ── Chat variant (default) ─────────────────────────────── */
    return (
        <form onSubmit={handleSubmit} className="relative max-w-4xl mx-auto">
            {/* Glow effect */}
            <div
                className={cn(
                    "absolute -inset-px sm:-inset-0.5 rounded-2xl bg-gradient-to-r from-primary/20 to-primary/10 opacity-0 blur transition-all duration-300",
                    isFocused && "opacity-100"
                )}
            />

            {/* Input container */}
            <div
                className={cn(
                    "relative rounded-2xl",
                    "bg-card/80 backdrop-blur-sm border border-foreground/20",
                    "shadow-lg shadow-black/5",
                    "transition-all duration-200",
                    isFocused && "border-primary/50"
                )}
            >
                {topSlot}

                {hasAttachments && (
                    <div className="px-3 pt-2.5 pb-0">
                        <AttachmentChips
                            attachments={attachmentProps.attachments}
                            onRemove={attachmentProps.onRemoveAttachment}
                        />
                    </div>
                )}

                {/* Input row */}
                <div className="flex items-end gap-1.5 p-2 sm:gap-2 sm:p-3">
                    {attachmentProps && !webSearchEnabled ? (
                        <AttachmentMenu
                            onFilesSelected={attachmentProps.onFilesSelected}
                            onUrlSubmitted={attachmentProps.onUrlSubmitted}
                            onOpenDocSelector={attachmentProps.onOpenDocSelector}
                            disabled={disabled}
                            urlLoading={attachmentProps.urlLoading}
                            forceOpenView={attachmentProps.forceOpenView}
                            onForceOpenHandled={attachmentProps.onForceOpenHandled}
                            librarySourceCount={attachmentProps.librarySourceCount}
                            selectedSourceCount={attachmentProps.selectedSourceCount}
                        />
                    ) : null}

                    {/* Web search toggle — always visible */}
                    {onToggleWebSearch !== undefined && (
                        <WebSearchToggle
                            enabled={webSearchEnabled ?? false}
                            onToggle={onToggleWebSearch}
                            disabled={disabled}
                            hasDocuments={hasDocuments}
                            onFirstEnable={onFirstWebSearchEnable}
                        />
                    )}

                    {/* Textarea — never disabled */}
                    <div className="flex-1 min-w-0">
                        <textarea
                            ref={textareaRef}
                            value={value}
                            onChange={(e) => onChange(e.target.value)}
                            onKeyDown={handleKeyDown}
                            onFocus={() => setIsFocused(true)}
                            onBlur={() => setIsFocused(false)}
                            placeholder={placeholder}
                            rows={1}
                            className={cn(
                                "w-full bg-transparent text-foreground placeholder-muted-foreground",
                                "text-base md:text-sm resize-none outline-none",
                                "min-h-[36px] sm:min-h-[40px] max-h-[200px] py-2 sm:py-2.5 px-1",
                            )}
                        />
                    </div>

                    {/* Keyboard hints */}
                    <AnimatePresence>
                        {value && !disabled && (
                            <motion.div
                                initial={{ opacity: 0, scale: 0.9 }}
                                animate={{ opacity: 1, scale: 1 }}
                                exit={{ opacity: 0, scale: 0.9 }}
                                className="hidden sm:flex items-center gap-2 text-xs"
                            >
                                <span className="flex items-center gap-1 px-2 py-1 rounded-lg bg-secondary text-muted-foreground">
                                    <kbd className="font-mono">↵</kbd> Send
                                </span>
                                <span className="flex items-center gap-1 px-2 py-1 rounded-lg bg-secondary text-muted-foreground">
                                    <kbd className="font-mono">⇧↵</kbd> New line
                                </span>
                            </motion.div>
                        )}
                    </AnimatePresence>

                    {/* Send button */}
                    <motion.button
                        type="submit"
                        disabled={!value.trim() || disabled}
                        className={cn(
                            "p-2 sm:p-2.5 rounded-xl transition-all",
                            value.trim() && !disabled
                                ? "bg-primary text-primary-foreground hover:bg-primary/90"
                                : "bg-secondary text-muted-foreground cursor-not-allowed"
                        )}
                        whileHover={value.trim() && !disabled ? { scale: 1.05 } : {}}
                        whileTap={value.trim() && !disabled ? { scale: 0.95 } : {}}
                    >
                        {disabled ? (
                            <Loader2 className="w-5 h-5 animate-spin" />
                        ) : value.trim() ? (
                            <Sparkles className="w-5 h-5" />
                        ) : (
                            <Send className="w-5 h-5" />
                        )}
                        <span className="sr-only">Send message</span>
                    </motion.button>
                </div>
            </div>

            {/* Helper text */}
            <p className="hidden sm:block text-center text-[11px] text-muted-foreground mt-2">
                Leepi.ai can make mistakes. Verify important information.
            </p>
        </form>
    )
}
