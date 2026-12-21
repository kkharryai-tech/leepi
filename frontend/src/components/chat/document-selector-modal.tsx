import { useState, useEffect } from 'react'
import type { Document } from '@/stores/documents-store'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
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
import { Search, FileText, Loader2, AlertCircle, Globe } from 'lucide-react'

interface DocumentSelectorModalProps {
    open: boolean
    onOpenChange: (open: boolean) => void
    onConfirm: (documentIds: string[]) => void
    onEnableWebSearch?: () => void
    initialSelectedIds?: string[]
}

export function DocumentSelectorModal({
    open,
    onOpenChange,
    onConfirm,
    onEnableWebSearch,
    initialSelectedIds = [],
}: DocumentSelectorModalProps) {
    // Fetch ALL documents (page_size=100 to avoid default 20 truncation)
    const { data: documents = [], isLoading } = useDocumentsQuery()
    const [searchQuery, setSearchQuery] = useState('')
    const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set(initialSelectedIds))

    // Sync internal state when modal opens (not on every prop change, to avoid
    // overwriting in-progress checkbox toggles while the modal is open)
    useEffect(() => {
        if (open) {
            setSelectedIds(new Set(initialSelectedIds))
        }
    }, [open]) // eslint-disable-line react-hooks/exhaustive-deps

    // Only show completed files — failed/processing files can't be queried
    const filteredDocuments = documents.filter((doc) => {
        if (doc.status !== 'completed') return false
        const query = searchQuery.toLowerCase()
        return (
            doc.title?.toLowerCase().includes(query) ||
            doc.filename?.toLowerCase().includes(query)
        )
    })

    const handleToggle = (docId: string) => {
        const newSelected = new Set(selectedIds)
        if (newSelected.has(docId)) {
            newSelected.delete(docId)
        } else {
            newSelected.add(docId)
        }
        setSelectedIds(newSelected)
    }

    const handleSelectAll = () => {
        setSelectedIds(new Set(filteredDocuments.map((d) => d.id)))
    }

    const handleSelectNone = () => {
        setSelectedIds(new Set())
    }

    const handleConfirm = () => {
        onConfirm(Array.from(selectedIds))
        onOpenChange(false)
    }

    const handleCancel = () => {
        setSelectedIds(new Set(initialSelectedIds))
        onOpenChange(false)
    }

    const handleWebSearch = () => {
        if (onEnableWebSearch) {
            onEnableWebSearch()
        }
        onConfirm([]) // Clear document selection
        onOpenChange(false)
    }

    const allSelected = filteredDocuments.length > 0 && selectedIds.size === filteredDocuments.length

    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="max-w-2xl max-h-[80vh] flex flex-col">
                <DialogHeader>
                    <DialogTitle>Select Files</DialogTitle>
                    <DialogDescription>
                        Choose which files to include in this session. Leave empty to use all
                        files.
                    </DialogDescription>
                </DialogHeader>

                <div className="flex-1 flex flex-col gap-4 min-h-0">
                    {/* Search */}
                    <div className="relative">
                        <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 h-4 w-4 text-muted-foreground" />
                        <Input
                            placeholder="Search files..."
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="pl-10"
                        />
                    </div>

                    {/* Select All / Select None */}
                    <div className="flex items-center justify-between px-1">
                        <div className="flex items-center gap-3">
                            <button
                                type="button"
                                onClick={handleSelectAll}
                                className={`text-sm font-medium cursor-pointer hover:underline ${
                                    allSelected ? 'text-muted-foreground' : 'text-primary'
                                }`}
                            >
                                Select all
                            </button>
                            <span className="text-muted-foreground text-xs">|</span>
                            <button
                                type="button"
                                onClick={handleSelectNone}
                                className={`text-sm font-medium cursor-pointer hover:underline ${
                                    selectedIds.size === 0 ? 'text-muted-foreground' : 'text-primary'
                                }`}
                            >
                                Select none
                            </button>
                        </div>
                        <Badge variant="secondary">
                            {selectedIds.size} of {filteredDocuments.length} selected
                        </Badge>
                    </div>

                    {/* Document List — native overflow-y-auto instead of Radix ScrollArea.
                       Radix ScrollArea's Viewport uses h-full which needs a definite CSS height
                       on the parent Root. A flex-computed height from flex-1 doesn't qualify,
                       so the Viewport never activates scrolling. Native overflow works reliably
                       with flex-computed heights. */}
                    <div className="flex-1 min-h-0 overflow-y-auto border rounded-lg">
                        {isLoading ? (
                            <div className="flex items-center justify-center py-12">
                                <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                            </div>
                        ) : filteredDocuments.length === 0 ? (
                            <div className="flex flex-col items-center justify-center py-12 text-center">
                                {documents.length === 0 ? (
                                    <>
                                        <AlertCircle className="h-12 w-12 text-muted-foreground mb-4" />
                                        <p className="text-sm text-muted-foreground">
                                            No files found. Upload files first.
                                        </p>
                                    </>
                                ) : (
                                    <>
                                        <FileText className="h-12 w-12 text-muted-foreground mb-4" />
                                        <p className="text-sm text-muted-foreground">
                                            No files match your search.
                                        </p>
                                    </>
                                )}
                            </div>
                        ) : (
                            <div className="p-2 space-y-1">
                                {filteredDocuments.map((doc) => (
                                    <div
                                        key={doc.id}
                                        className="flex items-start gap-3 p-3 rounded-lg hover:bg-accent cursor-pointer"
                                        onClick={() => handleToggle(doc.id)}
                                    >
                                        <Checkbox
                                            checked={selectedIds.has(doc.id)}
                                            onCheckedChange={() => handleToggle(doc.id)}
                                            onClick={(e) => e.stopPropagation()}
                                        />
                                        <div className="flex-1 min-w-0">
                                            <div className="flex items-start gap-2">
                                                <FileText className="h-4 w-4 mt-0.5 flex-shrink-0 text-muted-foreground" />
                                                <div className="flex-1 min-w-0">
                                                    <p className="font-medium text-sm line-clamp-1">
                                                        {doc.title}
                                                    </p>
                                                    <p className="text-xs text-muted-foreground line-clamp-1">
                                                        {doc.filename}
                                                    </p>
                                                    <span className="text-xs text-muted-foreground mt-1">
                                                        {(doc.fileSize / 1024).toFixed(0)} KB
                                                    </span>
                                                </div>
                                            </div>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>
                </div>

                <DialogFooter className="flex-row justify-between sm:justify-between gap-2">
                    <div className="flex gap-2">
                        <Button variant="outline" onClick={handleCancel}>
                            Cancel
                        </Button>
                        {onEnableWebSearch && (
                            <Button variant="outline" onClick={handleWebSearch}>
                                <Globe className="h-4 w-4 mr-2" />
                                Web Search
                            </Button>
                        )}
                    </div>
                    <Button onClick={handleConfirm}>
                        {selectedIds.size === 0
                            ? 'Use All Files'
                            : `Use ${selectedIds.size} File${selectedIds.size > 1 ? 's' : ''}`}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    )
}
