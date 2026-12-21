/**
 * ConnectorFilePicker — Modal for browsing and importing files
 * from a connected third-party provider (Google Drive, Notion, Slack).
 *
 * Features: search, folder navigation, multi-select, pagination,
 * and import with progress feedback.
 */

'use client'

import { useState, useEffect, useCallback } from 'react'
import { useBrowseConnector, useImportConnectorItems } from '@/hooks/mutations/use-connector-mutations'
import { type ConnectorProvider, type BrowseItem } from '@/lib/connectors-api'
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { Badge } from '@/components/ui/badge'
import { Search, FileText, Folder, Loader2, ChevronRight } from 'lucide-react'
import { ConnectorLogo } from '@/components/ui/connector-logos'

const PROVIDER_LABELS: Record<string, string> = {
    google_drive: 'Google Drive',
    notion: 'Notion',
    slack: 'Slack',
}

interface ConnectorFilePickerProps {
    /** Which provider to browse. */
    provider: ConnectorProvider
    /** Whether the dialog is open. */
    open: boolean
    /** Called when the dialog should close. */
    onOpenChange: (open: boolean) => void
    /** Called after items are successfully imported with the created document IDs. */
    onImported?: (documentIds: string[]) => void
}

export function ConnectorFilePicker({
    provider,
    open,
    onOpenChange,
    onImported,
}: ConnectorFilePickerProps) {
    const browseMutation = useBrowseConnector()
    const importMutation = useImportConnectorItems()

    const [browseItems, setBrowseItems] = useState<BrowseItem[]>([])
    const [browseNextPageToken, setBrowseNextPageToken] = useState<string | null>(null)
    const isBrowsing = browseMutation.isPending
    const isImporting = importMutation.isPending

    const [searchQuery, setSearchQuery] = useState('')
    const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set())
    const [folderStack, setFolderStack] = useState<{ id: string; name: string }[]>([])

    const currentFolderId = folderStack.length > 0
        ? folderStack[folderStack.length - 1].id
        : undefined

    const doBrowse = useCallback(async (query?: string, folderId?: string) => {
        setBrowseItems([])
        setBrowseNextPageToken(null)
        const result = await browseMutation.mutateAsync({ provider, query, folderId })
        setBrowseItems(result.items)
        setBrowseNextPageToken(result.nextPageToken)
    }, [provider, browseMutation])

    const doBrowseMore = useCallback(async () => {
        if (!browseNextPageToken) return
        const result = await browseMutation.mutateAsync({ provider, pageToken: browseNextPageToken })
        setBrowseItems(prev => [...prev, ...result.items])
        setBrowseNextPageToken(result.nextPageToken)
    }, [provider, browseNextPageToken, browseMutation])

    // Browse on open
    useEffect(() => {
        if (open) {
            doBrowse()
            setSelectedIds(new Set())
            setFolderStack([])
            setSearchQuery('')
        }
        return () => {
            if (!open) {
                setBrowseItems([])
                setBrowseNextPageToken(null)
            }
        }
    // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [open, provider])

    const handleSearch = useCallback((e: React.FormEvent) => {
        e.preventDefault()
        doBrowse(searchQuery || undefined, currentFolderId)
    }, [searchQuery, currentFolderId, doBrowse])

    const handleFolderClick = useCallback((item: BrowseItem) => {
        setFolderStack(prev => [...prev, { id: item.id, name: item.name }])
        doBrowse(undefined, item.id)
        setSearchQuery('')
    }, [doBrowse])

    const handleBreadcrumbClick = useCallback((index: number) => {
        if (index === -1) {
            setFolderStack([])
            doBrowse()
        } else {
            const newStack = folderStack.slice(0, index + 1)
            setFolderStack(newStack)
            doBrowse(undefined, newStack[newStack.length - 1].id)
        }
        setSearchQuery('')
    }, [doBrowse, folderStack])

    const handleToggle = useCallback((itemId: string) => {
        setSelectedIds(prev => {
            const next = new Set(prev)
            if (next.has(itemId)) next.delete(itemId)
            else next.add(itemId)
            return next
        })
    }, [])

    const handleImport = useCallback(async () => {
        const ids = Array.from(selectedIds)
        if (ids.length === 0) return
        const result = await importMutation.mutateAsync({ provider, itemIds: ids })
        if (result.documentIds.length > 0) {
            onImported?.(result.documentIds)
            onOpenChange(false)
        }
    }, [selectedIds, provider, importMutation, onImported, onOpenChange])

    const formatSize = (bytes: number | null) => {
        if (!bytes) return ''
        if (bytes < 1024) return `${bytes} B`
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`
        return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    }

    const label = PROVIDER_LABELS[provider] || provider

    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="max-w-2xl max-h-[80vh] flex flex-col">
                <DialogHeader>
                    <DialogTitle className="flex items-center gap-2">
                        <ConnectorLogo provider={provider} size={18} />
                        Import from {label}
                    </DialogTitle>
                    <DialogDescription>
                        Browse and select files to import into your knowledge base.
                    </DialogDescription>
                </DialogHeader>

                <div className="flex-1 flex flex-col gap-3 min-h-0">
                    {/* Search */}
                    <form onSubmit={handleSearch} className="relative">
                        <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
                        <Input
                            placeholder={`Search ${label}...`}
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="pl-10"
                        />
                    </form>

                    {/* Breadcrumb navigation */}
                    {folderStack.length > 0 && (
                        <div className="flex items-center gap-1 text-sm text-muted-foreground px-1 flex-wrap">
                            <button
                                onClick={() => handleBreadcrumbClick(-1)}
                                className="hover:text-foreground transition-colors"
                            >
                                Root
                            </button>
                            {folderStack.map((folder, i) => (
                                <span key={folder.id} className="flex items-center gap-1">
                                    <ChevronRight className="h-3 w-3" />
                                    <button
                                        onClick={() => handleBreadcrumbClick(i)}
                                        className="hover:text-foreground transition-colors truncate max-w-[150px]"
                                    >
                                        {folder.name}
                                    </button>
                                </span>
                            ))}
                        </div>
                    )}

                    {/* File list — native overflow-y-auto (not Radix ScrollArea) */}
                    <div className="flex-1 min-h-0 overflow-y-auto border rounded-lg">
                        {isBrowsing && browseItems.length === 0 ? (
                            <div className="flex items-center justify-center py-12">
                                <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                            </div>
                        ) : browseItems.length === 0 ? (
                            <div className="flex flex-col items-center justify-center py-12">
                                <FileText className="h-12 w-12 text-muted-foreground mb-4" />
                                <p className="text-sm text-muted-foreground">No items found</p>
                            </div>
                        ) : (
                            <div className="p-2 space-y-0.5">
                                {browseItems.map((item) => (
                                    <div
                                        key={item.id}
                                        className="flex items-center gap-3 px-3 py-2.5 rounded-lg hover:bg-accent cursor-pointer"
                                        onClick={() => item.isFolder ? handleFolderClick(item) : handleToggle(item.id)}
                                    >
                                        {item.isFolder ? (
                                            <Folder className="h-4 w-4 text-primary shrink-0" />
                                        ) : (
                                            <Checkbox
                                                checked={selectedIds.has(item.id)}
                                                onCheckedChange={() => handleToggle(item.id)}
                                                onClick={(e) => e.stopPropagation()}
                                            />
                                        )}
                                        <div className="flex-1 min-w-0">
                                            <p className="text-sm font-medium line-clamp-1">{item.name}</p>
                                        </div>
                                        {item.isFolder ? (
                                            <ChevronRight className="h-4 w-4 text-muted-foreground shrink-0" />
                                        ) : (
                                            <span className="text-xs text-muted-foreground shrink-0">
                                                {formatSize(item.sizeBytes)}
                                            </span>
                                        )}
                                    </div>
                                ))}

                                {/* Load more pagination */}
                                {browseNextPageToken && (
                                    <div className="pt-2 pb-1 flex justify-center">
                                        <Button
                                            variant="ghost"
                                            size="sm"
                                            onClick={doBrowseMore}
                                            disabled={isBrowsing}
                                        >
                                            {isBrowsing && (
                                                <Loader2 className="h-4 w-4 animate-spin mr-2" />
                                            )}
                                            Load more
                                        </Button>
                                    </div>
                                )}
                            </div>
                        )}
                    </div>
                </div>

                <DialogFooter>
                    {selectedIds.size > 0 && (
                        <Badge variant="secondary" className="mr-auto">
                            {selectedIds.size} selected
                        </Badge>
                    )}
                    <Button variant="outline" onClick={() => onOpenChange(false)}>
                        Cancel
                    </Button>
                    <Button
                        onClick={handleImport}
                        disabled={selectedIds.size === 0 || isImporting}
                    >
                        {isImporting ? (
                            <span className="flex items-center gap-2">
                                <Loader2 className="h-4 w-4 animate-spin" />
                                Importing...
                            </span>
                        ) : (
                            selectedIds.size === 0
                                ? 'Select items to import'
                                : `Import ${selectedIds.size} item${selectedIds.size !== 1 ? 's' : ''}`
                        )}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    )
}
