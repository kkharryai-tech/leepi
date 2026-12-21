"use client"

/**
 * Chat Page Content — Shared between /chat and /chat/sessions/[sessionId]
 *
 * Features:
 * - Two-panel layout: Sessions (left) | Chat (center)
 * - Unified "+" attachment sheet: Add new (upload/URL/connectors) | Use existing (library/web search)
 * - Passive status bar showing source filter + web search state
 * - Animated message list with spring physics
 * - Glassmorphism floating input with inline attachment menu
 * - Drag-and-drop file upload on the chat area
 * - Context-aware empty state with smart suggestions
 * - URL-based session routing
 * - Responsive: sessions panel collapses on mobile with toggle button
 */

import { useState, useRef, useCallback } from 'react'
import api from '@/lib/api'
import { trackEvent } from '@/lib/analytics'
import { useRouter, useParams, useSearchParams } from 'next/navigation'
import {
    Sparkles,
    X,
    Plus,
    Loader2,
    MessageSquare,
    Share2,
    Copy,
    PanelLeft,
    PanelLeftClose,
} from 'lucide-react'
import { MessageList } from '@/components/chat/message-list'
import { ChatInput } from '@/components/chat/chat-input'
import { ChatSessionsPanel } from '@/components/chat/chat-sessions-panel'
import { InlineDropzone } from '@/components/chat/inline-dropzone'
import { LeepiLogo } from '@/components/ui/leepi-logo'
import { ShortcutTooltip } from '@/components/ui/shortcut-tooltip'
import { toast } from 'sonner'
import { cn } from '@/lib/utils'
import { DocumentSelectorModal } from '@/components/chat/document-selector-modal'
import { useHotkey } from '@/hooks/use-hotkey'
import { useChatOrchestration } from '@/hooks/use-chat-orchestration'
import { useChatContext, type SuggestionAction } from '@/hooks/use-chat-context'
import { useStudioSuggestion } from '@/hooks/use-studio-suggestion'

/** Accepted file types — matches attachment-menu.tsx (includes audio + video) */
const ACCEPT_STRING = '.pdf,.txt,.md,.csv,.yaml,.yml,.html,.htm,.css,.json,.xml,.docx,.doc,.xlsx,.xls,.pptx,.ppt,.png,.jpg,.jpeg,.gif,.bmp,.tiff,.webp,.mp3,.wav,.m4a,.ogg,.flac,.mp4,.webm,.mov,.avi'

export function ChatPageContent() {
    const router = useRouter()
    const params = useParams()
    const searchParams = useSearchParams()
    const rawSessionId = typeof params.sessionId === 'string' ? params.sessionId : undefined
    // Vercel injects %%drp:...%% placeholders in static HTML for dynamic routes.
    // Guard against using them before client-side hydration replaces them.
    const sessionId = rawSessionId && !rawSessionId.includes('%') ? rawSessionId : undefined

    const [mobilePanel, setMobilePanel] = useState<'sessions' | null>(null)
    const [sidebarCollapsed, setSidebarCollapsed] = useState(true)
    const [forceMenuView, setForceMenuView] = useState<'main' | 'url' | null>(null)
    const fileInputRef = useRef<HTMLInputElement>(null)

    const {
        messages, sessions, currentSessionId, isStreaming, isLoading,
        selectedDocumentIds, webSearchEnabled, streamingMessageId,
        documents, isEmpty, wsIsReconnecting,
        inputValue, setInputValue, docSelectorOpen, setDocSelectorOpen,
        handleSend, handleSelectSession, handleNewChat,
        handleSuggestionClick, setSelectedDocumentIds, setWebSearchEnabled,
        addFiles, attachmentInputProps,
    } = useChatOrchestration({
        sessionId,
        initialQuery: searchParams.get('q') || undefined,
        onSessionChange: (sid) => {
            if (sid) router.push(`/chat/sessions/${sid}`)
            else router.push('/chat')
            setMobilePanel(null)
        },
    })

    // ---- Studio suggestion (Chat → Studio bridge) ----
    const studioSuggestion = useStudioSuggestion({ messages, isStreaming })

    // ---- Share state ----
    const [shareUrl, setShareUrl] = useState<string | null>(null)
    const [isCreatingShare, setIsCreatingShare] = useState(false)

    const handleShareSession = useCallback(async () => {
        if (!currentSessionId) return
        setIsCreatingShare(true)
        try {
            const res = await api.post(`/chat/sessions/${currentSessionId}/share`, { expires_in_hours: null })
            const url = res.data?.share_url || res.data?.shareUrl
            setShareUrl(url)
            if (url) {
                await navigator.clipboard.writeText(url)
                trackEvent('share_link_created', { type: 'chat_session' })
                toast.success('Link copied!', { description: 'Anyone with this link can view this conversation.' })
            }
        } catch {
            toast.error('Failed to create share link')
        } finally {
            setIsCreatingShare(false)
        }
    }, [currentSessionId])

    const handleCopyShareLink = useCallback(async () => {
        if (!shareUrl) return
        await navigator.clipboard.writeText(shareUrl)
        toast.success('Link copied!', { description: 'Share URL is on your clipboard.' })
    }, [shareUrl])

    const handleRevokeShare = useCallback(async () => {
        if (!currentSessionId) return
        try {
            await api.delete(`/chat/sessions/${currentSessionId}/share`)
            setShareUrl(null)
            toast.success('Share link revoked')
        } catch {
            toast.error('Failed to revoke share link')
        }
    }, [currentSessionId])

    // Keyboard shortcut: ⌘⇧S to share session
    useHotkey('mod+shift+s', handleShareSession, !!currentSessionId && messages.length > 1 && !shareUrl)

    // Reset share state when switching sessions
    const prevSessionRef = useRef(currentSessionId)
    if (prevSessionRef.current !== currentSessionId) {
        prevSessionRef.current = currentSessionId
        setShareUrl(null)
    }

    const hasDocuments = documents.length > 0
    const webSearchToastShown = useRef(false)
    const handleFirstWebSearchEnable = useCallback(() => {
        if (!webSearchToastShown.current) {
            webSearchToastShown.current = true
            toast.info('Web search enabled', {
                description: 'Answers will be sourced from the internet instead of your documents.',
            })
        }
    }, [])

    // Detect document-intent queries while web search is ON
    const DOC_INTENT_PATTERNS = /\b(my document|my file|my pdf|uploaded|in my|from my|my knowledge|my source|my data|my report|my paper|my notes)\b/i
    const wrappedHandleSend = useCallback((content: string) => {
        if (webSearchEnabled && DOC_INTENT_PATTERNS.test(content)) {
            toast.info('Tip: Web search is on', {
                description: 'Turn off the Web toggle to search your documents instead.',
                duration: 4000,
            })
        }
        handleSend(content)
    }, [webSearchEnabled, handleSend])

    const { placeholder, suggestions, emptyState } = useChatContext({
        documents,
        selectedDocumentIds,
        isEmpty,
        isAuthenticated: true,
        hasMessages: !isEmpty,
    })

    const handleSuggestionAction = useCallback((action: SuggestionAction) => {
        switch (action.type) {
            case 'send':
                handleSuggestionClick(action.prompt)
                break
            case 'upload':
                fileInputRef.current?.click()
                break
            case 'url':
                setForceMenuView('url')
                break
            case 'library':
                setDocSelectorOpen(true)
                break
        }
    }, [handleSuggestionClick, setDocSelectorOpen])

    return (
        // LAYOUT: h-full fills PageShell's <main> (which is flex-1 = viewport minus TopNav).
        // overflow-hidden is REQUIRED — without it <main>'s overflow-y-auto scrolls the whole page.
        // The internal scroll happens via ScrollArea in MessageList.
        // Every flex child in the chain down to ScrollArea must propagate height constraints.
        <div className="h-full flex overflow-hidden">
            {/* Hidden file input for upload suggestion pill */}
            <input
                ref={fileInputRef}
                type="file"
                multiple
                accept={ACCEPT_STRING}
                onChange={(e) => {
                    const files = Array.from(e.target.files || [])
                    if (files.length > 0) addFiles(files)
                    e.target.value = ''
                }}
                className="hidden"
                aria-hidden="true"
            />

            {/* LEFT: Sessions Panel — desktop, collapsed by default */}
            <div
                className={`hidden lg:flex shrink-0 border-r border-border overflow-hidden transition-[width] duration-200 ${
                    sidebarCollapsed ? 'w-0 border-r-0' : 'w-[280px]'
                }`}
            >
                <ChatSessionsPanel
                    className="w-[280px] min-w-[280px] bg-card"
                    sessions={sessions}
                    currentSessionId={currentSessionId}
                    isLoading={isLoading}
                    onSelectSession={handleSelectSession}
                />
            </div>

            {/* CENTER: Chat Area */}
            <div className="flex-1 flex flex-col min-w-0">
                {/* Action bar */}
                <div className="h-10 md:h-11 border-b border-border flex items-center justify-between px-4">
                    <div className="flex items-center gap-2">
                        {/* Desktop sidebar collapse toggle */}
                        <button
                            onClick={() => setSidebarCollapsed((c) => !c)}
                            className="hidden lg:flex items-center gap-1.5 px-2 py-1.5 rounded-lg text-xs font-medium text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
                            title={sidebarCollapsed ? 'Show history' : 'Hide history'}
                        >
                            {sidebarCollapsed ? <PanelLeft size={14} /> : <PanelLeftClose size={14} />}
                            {sidebarCollapsed && (
                                <span>
                                    History
                                    {sessions.length > 0 && (
                                        <span className="ml-1 text-[10px] bg-muted px-1.5 py-0.5 rounded-full">
                                            {sessions.length}
                                        </span>
                                    )}
                                </span>
                            )}
                        </button>
                    </div>
                    <div className="flex items-center gap-2">
                        <button
                            onClick={handleNewChat}
                            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium bg-primary text-primary-foreground hover:bg-primary/90 hover:scale-[1.02] active:scale-[0.97] transition-all min-h-[36px]"
                        >
                            <Plus className="w-4 h-4" />
                            <span className="hidden sm:inline">New Chat</span>
                        </button>
                        <button
                            onClick={() => setMobilePanel(mobilePanel === 'sessions' ? null : 'sessions')}
                            className={cn(
                                "lg:hidden flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs transition-all min-h-[36px]",
                                mobilePanel === 'sessions'
                                    ? "bg-primary/10 text-primary"
                                    : "text-muted-foreground hover:text-foreground hover:bg-secondary"
                            )}
                        >
                            <MessageSquare className="w-3.5 h-3.5" />
                            History
                        </button>
                    </div>
                </div>

                {/* Mobile panel dropdown — CSS transition avoids framer-motion layout thrash */}
                <div
                    className={cn(
                        "lg:hidden border-b border-border overflow-hidden transition-[max-height,opacity] duration-200 ease-out",
                        mobilePanel === 'sessions' ? "max-h-[50vh] opacity-100" : "max-h-0 opacity-0 border-b-0"
                    )}
                >
                    <ChatSessionsPanel
                        className="w-full bg-card"
                        sessions={sessions}
                        currentSessionId={currentSessionId}
                        isLoading={isLoading}
                        onSelectSession={handleSelectSession}
                    />
                </div>

                {/* Reconnection banner */}
                {wsIsReconnecting && (
                    <div className="flex items-center gap-2 px-4 py-2 bg-yellow-50 dark:bg-yellow-900/20 text-yellow-700 dark:text-yellow-300 text-sm border-b border-yellow-200 dark:border-yellow-800">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        Reconnecting to chat...
                    </div>
                )}

                {/* Contextual action bar — only shows share controls for active sessions */}
                <div
                    className={cn(
                        "px-3 sm:px-4 border-b border-border bg-card/30 flex items-center gap-1.5 sm:gap-2 overflow-x-auto scrollbar-none shrink-0 transition-[padding,opacity] duration-150",
                        (currentSessionId && messages.length > 1)
                            ? "py-1 sm:py-1.5 opacity-100"
                            : "py-0 opacity-0 h-0 border-b-0 overflow-hidden"
                    )}
                >
                    {/* Share session */}
                    {currentSessionId && messages.length > 1 && !shareUrl && (
                        <ShortcutTooltip shortcut="mod+shift+s" label="Share">
                            <button
                                onClick={handleShareSession}
                                disabled={isCreatingShare}
                                className="inline-flex items-center gap-1.5 px-2 sm:px-3 py-1 sm:py-1.5 rounded-full text-xs sm:text-sm border border-border bg-secondary/50 text-muted-foreground hover:text-foreground hover:bg-secondary transition-all shrink-0 disabled:opacity-50"
                                data-testid="share-button"
                            >
                                {isCreatingShare ? (
                                    <Loader2 className="w-3 h-3 sm:w-3.5 sm:h-3.5 animate-spin" />
                                ) : (
                                    <Share2 className="w-3 h-3 sm:w-3.5 sm:h-3.5" />
                                )}
                                <span className="hidden sm:inline">Share</span>
                            </button>
                        </ShortcutTooltip>
                    )}
                    {shareUrl && (
                        <>
                            <button
                                onClick={handleCopyShareLink}
                                className="inline-flex items-center gap-1.5 px-2 sm:px-3 py-1 sm:py-1.5 rounded-full text-xs sm:text-sm border border-primary/50 bg-primary/10 text-primary hover:bg-primary/20 transition-all shrink-0"
                                data-testid="copy-link-button"
                            >
                                <Copy className="w-3 h-3 sm:w-3.5 sm:h-3.5" />
                                <span className="hidden sm:inline">Copy Link</span>
                            </button>
                            <button
                                onClick={handleRevokeShare}
                                className="inline-flex items-center gap-1 px-2 py-1 sm:py-1.5 rounded-full text-xs sm:text-sm border border-red-200 bg-red-50 text-red-600 hover:bg-red-100 dark:border-red-800 dark:bg-red-900/30 dark:text-red-400 transition-all shrink-0"
                            >
                                <X className="w-3 h-3" />
                            </button>
                        </>
                    )}
                </div>

                {/* Document Selector Modal */}
                <DocumentSelectorModal
                    open={docSelectorOpen}
                    onOpenChange={setDocSelectorOpen}
                    onConfirm={setSelectedDocumentIds}
                    onEnableWebSearch={() => setWebSearchEnabled(true)}
                    initialSelectedIds={selectedDocumentIds}
                />

                {/* Chat Content — wrapped in InlineDropzone for drag-and-drop */}
                <InlineDropzone onDrop={addFiles} disabled={isStreaming}>
                <div className="flex-1 flex flex-col overflow-hidden">
                    {isEmpty ? (
                        /* Empty State — Logo + centered input with suggestion pills */
                        <div className="flex-1 flex flex-col items-center justify-end sm:justify-center p-4 pb-6 sm:p-6">
                            <div className="mb-4 sm:mb-8">
                                <LeepiLogo size="lg" variant="hero" className="text-5xl sm:text-7xl" />
                            </div>

                            <div className="w-full max-w-2xl">
                                <ChatInput
                                    value={inputValue}
                                    onChange={setInputValue}
                                    onSend={wrappedHandleSend}
                                    disabled={isStreaming}
                                    placeholder={placeholder}
                                    webSearchEnabled={webSearchEnabled}
                                    onToggleWebSearch={() => setWebSearchEnabled(!webSearchEnabled)}
                                    hasDocuments={hasDocuments}
                                    onFirstWebSearchEnable={handleFirstWebSearchEnable}
                                    attachmentProps={{
                                        ...attachmentInputProps,
                                        forceOpenView: forceMenuView,
                                        onForceOpenHandled: () => setForceMenuView(null),
                                    }}
                                    topSlot={
                                        <div className="flex flex-wrap gap-2 px-3 pt-3 pb-1">
                                            {suggestions.map((suggestion) => (
                                                <button
                                                    key={suggestion.title}
                                                    onClick={() => handleSuggestionAction(suggestion.action)}
                                                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs border border-border bg-secondary/50 text-muted-foreground hover:text-foreground hover:bg-secondary hover:border-primary/40 transition-all"
                                                >
                                                    <suggestion.icon className="w-3 h-3" />
                                                    {suggestion.title}
                                                </button>
                                            ))}
                                        </div>
                                    }
                                />
                            </div>
                        </div>
                    ) : (
                        /* Active Chat — messages + input pinned to bottom */
                        <>
                            <div className="flex-1 overflow-hidden">
                                <MessageList
                                    messages={messages}
                                    isStreaming={isStreaming}
                                    streamingMessageId={streamingMessageId}
                                    onUploadDocuments={() => setDocSelectorOpen(true)}
                                    onEnableWebSearch={() => setWebSearchEnabled(true)}
                                    webSearchEnabled={webSearchEnabled}
                                    onSendMessage={wrappedHandleSend}
                                    hasDocuments={documents.length > 0}
                                    studioSuggestion={studioSuggestion}
                                    selectedDocumentIds={selectedDocumentIds}
                                />
                            </div>

                            <div className="px-2 py-2 pb-3 sm:p-4 sm:pb-6">
                                <ChatInput
                                    value={inputValue}
                                    onChange={setInputValue}
                                    onSend={wrappedHandleSend}
                                    disabled={isStreaming}
                                    placeholder={placeholder}
                                    webSearchEnabled={webSearchEnabled}
                                    onToggleWebSearch={() => setWebSearchEnabled(!webSearchEnabled)}
                                    hasDocuments={hasDocuments}
                                    onFirstWebSearchEnable={handleFirstWebSearchEnable}
                                    attachmentProps={{
                                        ...attachmentInputProps,
                                        forceOpenView: forceMenuView,
                                        onForceOpenHandled: () => setForceMenuView(null),
                                    }}
                                />
                            </div>
                        </>
                    )}
                </div>
                </InlineDropzone>
            </div>

        </div>
    )
}
