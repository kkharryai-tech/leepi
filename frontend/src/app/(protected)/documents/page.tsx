"use client"

/**
 * Documents Page - Google Drive-Style Document Management
 *
 * Full-width layout with inline folder cards, sortable columns,
 * "+ New" button, and compact toolbar.
 */

import { useState, useMemo, useDeferredValue, useEffect, useRef } from 'react'
import { useShallow } from 'zustand/react/shallow'
import { trackEvent } from '@/lib/analytics'
import { motion, AnimatePresence } from 'framer-motion'
import {
    FileText,
    Search,
    Grid,
    List,
    RefreshCw,
    PanelLeftClose,
    PanelLeft,
    FolderOpen,
    Folder,
    Plus,
    Upload,
    Link,
    FolderPlus,
    Library,
} from 'lucide-react'
import { EmptyStateIllustration } from '@/components/ui/empty-state-illustration'
import { DocumentList } from '@/components/documents/document-list'
import { FolderTree } from '@/components/documents/FolderTree'
import { FolderBreadcrumb } from '@/components/documents/FolderBreadcrumb'
import { ShareFolderModal } from '@/components/documents/ShareFolderModal'
import { MoveToFolderModal } from '@/components/documents/MoveToFolderModal'
import { useDocuments } from '@/stores/documents-store'
import { useDocumentsQuery, useFolderTreeQuery } from '@/hooks/queries/use-documents-queries'
import type { Folder as FolderType, Document } from '@/stores/documents-store'
import { ExportModal, ExportFormat } from '@/components/shared/export-modal'
import { useExport } from '@/hooks/use-export'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { AttachmentMenu } from '@/components/chat/attachment-menu'
import { AttachmentChips } from '@/components/chat/attachment-chips'
import { useFileAttachment } from '@/hooks/use-file-attachment'
import { DocumentSelectorModal } from '@/components/chat/document-selector-modal'
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useCreateFolder } from '@/hooks/mutations/use-document-mutations'


export default function DocumentsPage() {
    // --- Client state from Zustand (folder navigation) ---
    const selectFolder = useDocuments(s => s.selectFolder)
    const { selectedFolderId, breadcrumbs } = useDocuments(
        useShallow(s => ({
            selectedFolderId: s.selectedFolderId,
            breadcrumbs: s.breadcrumbs,
        }))
    )

    // --- Server state from TanStack Query (auto-fetched, cached) ---
    const { data: documents = [], isLoading: docsLoading, refetch: refetchDocs } = useDocumentsQuery()
    const { data: folderTree = [], isLoading: foldersLoading, refetch: refetchFolders } = useFolderTreeQuery()
    const isLoading = docsLoading || foldersLoading

    // --- File attachment (upload/URL ingestion via AttachmentMenu) ---
    const {
        attachments,
        addFiles,
        addUrl,
        removeAttachment,
        isUploading,
    } = useFileAttachment()
    const [docSelectorOpen, setDocSelectorOpen] = useState(false)
    const createFolderMutation = useCreateFolder()

    const [searchQuery, setSearchQuery] = useState('')
    const [viewMode, setViewMode] = useState<'grid' | 'list'>('list')
    const [showExport, setShowExport] = useState(false)
    const [showSidebar, setShowSidebar] = useState(true)
    const [mobileFolders, setMobileFolders] = useState(false)

    // Modal states
    const [shareModalFolder, setShareModalFolder] = useState<FolderType | null>(null)
    const [moveTarget, setMoveTarget] = useState<{
        type: 'document'
        document: Document
    } | {
        type: 'folder'
        folder: FolderType
    } | null>(null)

    const { exportData } = useExport({ endpoint: '/documents/export', filename: 'documents' })

    const handleExport = async (format: ExportFormat) => {
        await exportData(format)
    }

    // Defer search input so React can keep the input responsive during
    // rapid typing while filtering the list at a lower priority.
    const deferredSearch = useDeferredValue(searchQuery)

    // Track search events (debounced — fires when deferredSearch settles)
    const prevSearchRef = useRef('')
    useEffect(() => {
        if (deferredSearch && deferredSearch !== prevSearchRef.current) {
            trackEvent('search_performed', { query_length: deferredSearch.length })
        }
        prevSearchRef.current = deferredSearch
    }, [deferredSearch])

    // Memoized client-side filtering: by folder, then by deferred search query.
    const filteredDocs = useMemo(() => {
        const visible = selectedFolderId
            ? documents.filter(d => d.folderId === selectedFolderId)
            : documents

        if (!deferredSearch) return visible

        const query = deferredSearch.toLowerCase()
        return visible.filter(doc =>
            doc.title?.toLowerCase().includes(query) ||
            doc.filename?.toLowerCase().includes(query)
        )
    }, [documents, selectedFolderId, deferredSearch])

    const currentFolder = useMemo(
        () => selectedFolderId
            ? folderTree.find(f => f.id === selectedFolderId) ?? null
            : null,
        [selectedFolderId, folderTree]
    )

    // Root-level folders for inline folder cards (only at root)
    const rootFolders = useMemo(
        () => folderTree.filter(f => !(f as any).parentId),
        [folderTree]
    )

    const handleNewFolder = async () => {
        const name = prompt('Folder name:')
        if (name?.trim()) {
            await createFolderMutation.mutateAsync({
                name: name.trim(),
                parentId: selectedFolderId,
            })
        }
    }

    return (
        <div className="h-full flex">
            {/* Folder Tree Sidebar */}
            <AnimatePresence>
                {showSidebar && (
                    <motion.aside
                        initial={{ width: 0, opacity: 0 }}
                        animate={{ width: 260, opacity: 1 }}
                        exit={{ width: 0, opacity: 0 }}
                        transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}
                        className="hidden lg:flex border-r border-border bg-card overflow-hidden flex-shrink-0"
                    >
                        <FolderTree
                            onShareFolder={setShareModalFolder}
                            onMoveFolder={folder => setMoveTarget({ type: 'folder', folder })}
                        />
                    </motion.aside>
                )}
            </AnimatePresence>

            {/* Main Content */}
            <div className="flex-1 flex flex-col overflow-hidden">
                {/* Compact toolbar */}
                <div className="h-11 border-b border-border flex items-center justify-between px-3 sm:px-4">
                    <div className="flex items-center gap-2 sm:gap-3">
                        {/* Desktop sidebar toggle */}
                        <motion.button
                            onClick={() => setShowSidebar(!showSidebar)}
                            className="hidden lg:flex w-9 h-9 rounded-xl items-center justify-center text-muted-foreground hover:text-foreground hover:bg-secondary transition-all"
                            whileHover={{ scale: 1.05 }}
                            whileTap={{ scale: 0.95 }}
                        >
                            {showSidebar ? (
                                <PanelLeftClose className="w-5 h-5" />
                            ) : (
                                <PanelLeft className="w-5 h-5" />
                            )}
                        </motion.button>

                        {/* Mobile folder toggle */}
                        <button
                            onClick={() => setMobileFolders(f => !f)}
                            className={cn(
                                "lg:hidden flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs transition-colors",
                                mobileFolders
                                    ? "bg-primary/10 text-primary"
                                    : "text-muted-foreground hover:text-foreground hover:bg-secondary"
                            )}
                        >
                            <FolderOpen className="w-3.5 h-3.5" />
                            Folders
                        </button>

                        {/* Breadcrumb or title */}
                        {selectedFolderId ? (
                            <FolderBreadcrumb
                                folders={breadcrumbs}
                                currentFolder={currentFolder}
                                onNavigate={selectFolder}
                            />
                        ) : (
                            <h1 className="font-semibold text-foreground flex items-center gap-2 text-sm truncate">
                                <FileText className="w-4 h-4 text-primary shrink-0" />
                                <span className="truncate">Knowledge Base</span>
                            </h1>
                        )}

                        {/* Item count */}
                        <span className="text-xs text-muted-foreground hidden sm:inline">
                            {filteredDocs.length} source{filteredDocs.length !== 1 ? 's' : ''}
                        </span>
                    </div>

                    <div className="flex items-center gap-2">
                        {/* Search */}
                        <div className="relative hidden sm:block">
                            <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-muted-foreground" />
                            <Input
                                placeholder="Search..."
                                value={searchQuery}
                                onChange={(e) => setSearchQuery(e.target.value)}
                                className="pl-8 h-8 w-40 lg:w-56 bg-card border-border text-sm"
                            />
                        </div>

                        {/* View Mode Toggle */}
                        <div className="flex items-center gap-0.5 p-0.5 rounded-lg bg-card border border-border">
                            <button
                                onClick={() => setViewMode('list')}
                                className={cn(
                                    "p-1.5 rounded-md transition-colors",
                                    viewMode === 'list' ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground"
                                )}
                                data-testid="view-toggle-list"
                            >
                                <List className="w-3.5 h-3.5" />
                            </button>
                            <button
                                onClick={() => setViewMode('grid')}
                                className={cn(
                                    "p-1.5 rounded-md transition-colors",
                                    viewMode === 'grid' ? "bg-secondary text-foreground" : "text-muted-foreground hover:text-foreground"
                                )}
                                data-testid="view-toggle-grid"
                            >
                                <Grid className="w-3.5 h-3.5" />
                            </button>
                        </div>

                        <motion.button
                            onClick={() => { refetchDocs(); refetchFolders() }}
                            disabled={isLoading}
                            className="w-8 h-8 rounded-lg flex items-center justify-center text-muted-foreground hover:text-foreground hover:bg-secondary transition-all disabled:opacity-50"
                            whileHover={{ scale: 1.05 }}
                            whileTap={{ scale: 0.95 }}
                        >
                            <RefreshCw className={cn("w-3.5 h-3.5", isLoading && "animate-spin")} />
                        </motion.button>

                        {/* + New button */}
                        <DropdownMenu>
                            <DropdownMenuTrigger asChild>
                                <Button size="sm" className="h-8 gap-1 text-xs font-medium">
                                    <Plus className="w-3.5 h-3.5" />
                                    + New
                                </Button>
                            </DropdownMenuTrigger>
                            <DropdownMenuContent align="end">
                                <DropdownMenuItem onClick={() => {
                                    const input = document.createElement('input')
                                    input.type = 'file'
                                    input.multiple = true
                                    input.onchange = (e) => {
                                        const files = (e.target as HTMLInputElement).files
                                        if (files) addFiles(Array.from(files))
                                    }
                                    input.click()
                                }}>
                                    <Upload className="w-4 h-4 mr-2" />
                                    Upload files
                                </DropdownMenuItem>
                                <DropdownMenuItem onClick={() => {
                                    const url = prompt('Enter URL:')
                                    if (url?.trim()) addUrl(url.trim())
                                }}>
                                    <Link className="w-4 h-4 mr-2" />
                                    Upload URL
                                </DropdownMenuItem>
                                <DropdownMenuItem onClick={handleNewFolder}>
                                    <FolderPlus className="w-4 h-4 mr-2" />
                                    New folder
                                </DropdownMenuItem>
                                <DropdownMenuItem onClick={() => setDocSelectorOpen(true)}>
                                    <Library className="w-4 h-4 mr-2" />
                                    From library
                                </DropdownMenuItem>
                            </DropdownMenuContent>
                        </DropdownMenu>
                    </div>
                </div>

                {/* Mobile folder dropdown */}
                <AnimatePresence>
                    {mobileFolders && (
                        <motion.div
                            initial={{ height: 0, opacity: 0 }}
                            animate={{ height: 'auto', opacity: 1 }}
                            exit={{ height: 0, opacity: 0 }}
                            transition={{ duration: 0.2 }}
                            className="lg:hidden overflow-hidden border-b border-border"
                        >
                            <div className="max-h-[40vh] overflow-y-auto bg-card">
                                <FolderTree
                                    onShareFolder={setShareModalFolder}
                                    onMoveFolder={folder => setMoveTarget({ type: 'folder', folder })}
                                />
                            </div>
                        </motion.div>
                    )}
                </AnimatePresence>

                {/* Upload progress chips */}
                {attachments.length > 0 && (
                    <div className="px-4 py-2 border-b border-border bg-card/50">
                        <AttachmentChips
                            attachments={attachments}
                            onRemove={removeAttachment}
                        />
                    </div>
                )}

                {/* Content Area — full width, no max-w constraint */}
                <div className="flex-1 overflow-auto">
                    <div className="px-4 py-3">
                        {/* Mobile search */}
                        <div className="sm:hidden mb-3">
                            <div className="relative">
                                <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
                                <Input
                                    placeholder="Search sources..."
                                    value={searchQuery}
                                    onChange={(e) => setSearchQuery(e.target.value)}
                                    className="pl-9 bg-card border-border"
                                />
                            </div>
                        </div>

                        {/* Mobile item count */}
                        <p className="text-xs text-muted-foreground sm:hidden mb-3">
                            {filteredDocs.length} source{filteredDocs.length !== 1 ? 's' : ''}
                        </p>

                        {/* Inline Folder Cards (Google Drive style — root only) */}
                        {!selectedFolderId && rootFolders.length > 0 && (
                            <div data-testid="inline-folder-cards" className="mb-4">
                                <h3 className="text-xs font-medium text-muted-foreground uppercase tracking-wider mb-2">Folders</h3>
                                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-2">
                                    {rootFolders.map(folder => (
                                        <button
                                            key={folder.id}
                                            onClick={() => selectFolder(folder.id)}
                                            className="flex items-center gap-2.5 px-3 py-2.5 rounded-lg border border-border bg-card hover:bg-secondary/50 transition-colors text-left group"
                                        >
                                            <Folder className="w-5 h-5 text-muted-foreground group-hover:text-primary shrink-0" />
                                            <div className="min-w-0 flex-1">
                                                <span className="text-sm font-medium truncate block">{folder.name}</span>
                                                {folder.documentCount != null && (
                                                    <span className="text-[11px] text-muted-foreground">
                                                        {folder.documentCount} item{folder.documentCount !== 1 ? 's' : ''}
                                                    </span>
                                                )}
                                            </div>
                                        </button>
                                    ))}
                                </div>
                            </div>
                        )}

                        {/* Document List */}
                        <DocumentList
                            documents={filteredDocs}
                            viewMode={viewMode}
                            onMoveDocument={doc => setMoveTarget({ type: 'document', document: doc })}
                        />

                        {/* Empty State */}
                        {filteredDocs.length === 0 && !isLoading && (
                            <div className="text-center py-16">
                                <EmptyStateIllustration variant="knowledge-base" className="mb-4" />
                                <h3 className="text-lg font-medium text-foreground mb-2">
                                    No sources yet
                                </h3>
                                <p className="text-muted-foreground mb-6 max-w-sm mx-auto">
                                    {searchQuery
                                        ? `No sources match "${searchQuery}"`
                                        : "Upload documents, images, audio, or video — Leepi transcribes, captions, and makes everything searchable with AI."}
                                </p>
                                {!searchQuery && (
                                    <div className="inline-flex">
                                        <AttachmentMenu
                                            onFilesSelected={addFiles}
                                            onUrlSubmitted={(url) => { addUrl(url) }}
                                            onOpenDocSelector={() => setDocSelectorOpen(true)}
                                            disabled={isUploading}
                                            librarySourceCount={documents.length}
                                        />
                                    </div>
                                )}
                            </div>
                        )}

                        {/* Export Modal */}
                        <ExportModal
                            isOpen={showExport}
                            onClose={() => setShowExport(false)}
                            onExport={handleExport}
                            title="Export Documents"
                            description="Export your document list"
                            availableFormats={['csv', 'json']}
                        />
                    </div>
                </div>
            </div>

            {/* Share Folder Modal */}
            <ShareFolderModal
                folder={shareModalFolder}
                isOpen={!!shareModalFolder}
                onClose={() => setShareModalFolder(null)}
            />

            {/* Move Modal */}
            <MoveToFolderModal
                target={moveTarget}
                isOpen={!!moveTarget}
                onClose={() => setMoveTarget(null)}
            />

            {/* Document Selector Modal (from library) */}
            <DocumentSelectorModal
                open={docSelectorOpen}
                onOpenChange={setDocSelectorOpen}
                onConfirm={() => setDocSelectorOpen(false)}
            />
        </div>
    )
}
