import { useState, useMemo } from 'react'
import { useDocuments } from '@/stores/documents-store'
import type { Folder } from '@/stores/documents-store'
import { useDocumentsQuery, useFolderTreeQuery } from '@/hooks/queries/use-documents-queries'
import { useCreateFolder, useRenameFolder, useDeleteFolder } from '@/hooks/mutations/use-document-mutations'
import {
    Folder as FolderIcon,
    Plus,
    MoreHorizontal,
    Pencil,
    Trash2,
    Share2,
    FolderInput,
    Clock,
    ChevronRight,
    FileText
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuSeparator,
    DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from '@/components/ui/dialog'

interface FolderTreeProps {
    onShareFolder?: (folder: Folder) => void
    onMoveFolder?: (folder: Folder) => void
}

export function FolderTree({ onShareFolder, onMoveFolder }: FolderTreeProps) {
    const { selectedFolderId, selectFolder } = useDocuments()
    const { data: folderTree = [], isLoading: foldersLoading } = useFolderTreeQuery()
    const { data: documents = [] } = useDocumentsQuery()
    const createFolderMutation = useCreateFolder()
    const renameFolderMutation = useRenameFolder()
    const deleteFolderMutation = useDeleteFolder()

    // Compute folder doc counts client-side from loaded documents
    const folderDocCounts = useMemo(() => {
        const counts: Record<string, number> = {}
        for (const doc of documents) {
            if (doc.folderId) {
                counts[doc.folderId] = (counts[doc.folderId] || 0) + 1
            }
        }
        return counts
    }, [documents])

    // Recent documents (last 7 days)
    const recentDocCount = useMemo(() => {
        const sevenDaysAgo = new Date()
        sevenDaysAgo.setDate(sevenDaysAgo.getDate() - 7)
        return documents.filter(d => new Date(d.createdAt) >= sevenDaysAgo).length
    }, [documents])

    // Category state
    const [activeCategory, setActiveCategory] = useState<'all' | 'recent' | null>('all')
    const [showCreateDialog, setShowCreateDialog] = useState(false)
    const [newFolderName, setNewFolderName] = useState('')
    const [expandedFolders, setExpandedFolders] = useState<Set<string>>(new Set())

    // Build tree structure
    const { rootFolders, childFoldersMap } = useMemo(() => {
        const userFolders = folderTree.filter(f => !f.isDefault)
        const childMap: Record<string, Folder[]> = {}
        const roots: Folder[] = []

        for (const folder of userFolders) {
            if ((folder as any).parentId) {
                const parentId = (folder as any).parentId
                if (!childMap[parentId]) childMap[parentId] = []
                childMap[parentId].push(folder)
            } else {
                roots.push(folder)
            }
        }

        return { rootFolders: roots, childFoldersMap: childMap }
    }, [folderTree])

    const toggleExpand = (folderId: string) => {
        setExpandedFolders(prev => {
            const next = new Set(prev)
            if (next.has(folderId)) {
                next.delete(folderId)
            } else {
                next.add(folderId)
            }
            return next
        })
    }

    const handleCreateFolder = async () => {
        if (!newFolderName.trim()) return
        try {
            await createFolderMutation.mutateAsync({ name: newFolderName.trim(), parentId: null })
            setShowCreateDialog(false)
            setNewFolderName('')
        } catch {
            // Toast handled by mutation hook
        }
    }

    const handleCategoryClick = (category: 'all' | 'recent') => {
        setActiveCategory(category)
        selectFolder(null)
    }

    if (foldersLoading && folderTree.length === 0) {
        return (
            <div className="w-64 border-r border-border h-full overflow-y-auto bg-card/50">
                <div className="p-4 space-y-2">
                    {[1, 2, 3].map(i => (
                        <div key={i} className="h-8 bg-muted rounded animate-pulse" />
                    ))}
                </div>
            </div>
        )
    }

    return (
        <div className="w-64 border-r border-border h-full overflow-y-auto bg-card/50">
            <div className="p-4">
                {/* Categories */}
                <div className="mb-4 space-y-0.5">
                    {/* All Sources */}
                    <div
                        className={cn(
                            "flex items-center gap-2 px-2 py-1.5 rounded cursor-pointer hover:bg-muted",
                            activeCategory === 'all' && selectedFolderId === null && "bg-primary/10 text-primary"
                        )}
                        onClick={() => handleCategoryClick('all')}
                    >
                        <FileText className="h-4 w-4 text-muted-foreground" />
                        <span className="text-sm font-medium flex-1">All Sources</span>
                        {documents.length > 0 && (
                            <span className="text-xs text-muted-foreground">{documents.length}</span>
                        )}
                    </div>

                    {/* Recent */}
                    <div
                        className={cn(
                            "flex items-center gap-2 px-2 py-1.5 rounded cursor-pointer hover:bg-muted",
                            activeCategory === 'recent' && selectedFolderId === null && "bg-primary/10 text-primary"
                        )}
                        onClick={() => handleCategoryClick('recent')}
                    >
                        <Clock className="h-4 w-4 text-muted-foreground" />
                        <span className="text-sm font-medium flex-1">Recent</span>
                        {recentDocCount > 0 && (
                            <span className="text-xs text-muted-foreground">{recentDocCount}</span>
                        )}
                    </div>

                    {/* All Documents (legacy root) */}
                    <div
                        className={cn(
                            "flex items-center gap-2 px-2 py-1.5 rounded cursor-pointer hover:bg-muted",
                            activeCategory === null && selectedFolderId === null && "bg-primary/10 text-primary"
                        )}
                        onClick={() => {
                            setActiveCategory(null)
                            selectFolder(null)
                        }}
                    >
                        <FolderIcon className="h-4 w-4 text-muted-foreground" />
                        <span className="text-sm font-medium">All Documents</span>
                    </div>
                </div>

                {/* My Folders section */}
                {(() => {
                    return rootFolders.length > 0 ? (
                        <div className="mt-4">
                            <div className="flex items-center justify-between mb-2 px-2">
                                <h4 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                                    My Folders
                                </h4>
                                <Button
                                    variant="ghost"
                                    size="icon"
                                    className="h-6 w-6"
                                    onClick={() => {
                                        setNewFolderName('')
                                        setShowCreateDialog(true)
                                    }}
                                    title="New Folder"
                                >
                                    <Plus className="h-4 w-4" />
                                </Button>
                            </div>
                            {rootFolders.map(folder => (
                                <FolderNode
                                    key={folder.id}
                                    folder={folder}
                                    depth={0}
                                    documentCount={folderDocCounts[folder.id] || 0}
                                    isSelected={folder.id === selectedFolderId}
                                    isExpanded={expandedFolders.has(folder.id)}
                                    hasChildren={(childFoldersMap[folder.id]?.length ?? 0) > 0}
                                    onSelect={(id) => {
                                        setActiveCategory(null)
                                        selectFolder(id)
                                    }}
                                    onToggleExpand={toggleExpand}
                                    onRename={async (id, name) => { await renameFolderMutation.mutateAsync({ folderId: id, name }) }}
                                    onDelete={async (id) => { await deleteFolderMutation.mutateAsync(id) }}
                                    onShare={onShareFolder}
                                    onMove={onMoveFolder}
                                    childFolders={childFoldersMap[folder.id] || []}
                                    childFoldersMap={childFoldersMap}
                                    folderDocCounts={folderDocCounts}
                                    expandedFolders={expandedFolders}
                                    selectedFolderId={selectedFolderId}
                                />
                            ))}
                        </div>
                    ) : (
                        <div className="mt-4 flex items-center justify-between px-2">
                            <span className="text-xs text-muted-foreground">No folders yet</span>
                            <Button
                                variant="ghost"
                                size="icon"
                                className="h-6 w-6"
                                onClick={() => {
                                    setNewFolderName('')
                                    setShowCreateDialog(true)
                                }}
                                title="New Folder"
                            >
                                <Plus className="h-4 w-4" />
                            </Button>
                        </div>
                    )
                })()}
            </div>

            {/* Create Folder Dialog */}
            <Dialog open={showCreateDialog} onOpenChange={setShowCreateDialog}>
                <DialogContent className="sm:max-w-md">
                    <DialogHeader>
                        <DialogTitle>Create New Folder</DialogTitle>
                        <DialogDescription>
                            Create a new folder to organize your documents
                        </DialogDescription>
                    </DialogHeader>
                    <div className="py-4">
                        <Input
                            placeholder="Folder name"
                            value={newFolderName}
                            onChange={e => setNewFolderName(e.target.value)}
                            onKeyDown={e => {
                                if (e.key === 'Enter') handleCreateFolder()
                            }}
                            autoFocus
                        />
                    </div>
                    <DialogFooter>
                        <Button
                            variant="outline"
                            onClick={() => setShowCreateDialog(false)}
                            disabled={createFolderMutation.isPending}
                        >
                            Cancel
                        </Button>
                        <Button
                            onClick={handleCreateFolder}
                            disabled={!newFolderName.trim() || createFolderMutation.isPending}
                        >
                            {createFolderMutation.isPending ? 'Creating...' : 'Create'}
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    )
}

interface FolderNodeProps {
    folder: Folder
    depth: number
    documentCount: number
    isSelected: boolean
    isExpanded: boolean
    hasChildren: boolean
    onSelect: (id: string) => void
    onToggleExpand: (id: string) => void
    onRename: (id: string, name: string) => Promise<void>
    onDelete: (id: string) => Promise<void>
    onShare?: (folder: Folder) => void
    onMove?: (folder: Folder) => void
    childFolders: Folder[]
    childFoldersMap: Record<string, Folder[]>
    folderDocCounts: Record<string, number>
    expandedFolders: Set<string>
    selectedFolderId: string | null
}

function FolderNode({
    folder,
    depth,
    documentCount,
    isSelected,
    isExpanded,
    hasChildren,
    onSelect,
    onToggleExpand,
    onRename,
    onDelete,
    onShare,
    onMove,
    childFolders,
    childFoldersMap,
    folderDocCounts,
    expandedFolders,
    selectedFolderId,
}: FolderNodeProps) {
    const [isEditing, setIsEditing] = useState(false)
    const [editName, setEditName] = useState(folder.name)
    const [isDeleting, setIsDeleting] = useState(false)

    const handleRename = async () => {
        if (editName.trim() && editName !== folder.name) {
            await onRename(folder.id, editName.trim())
        }
        setIsEditing(false)
    }

    const handleDelete = async () => {
        setIsDeleting(true)
        try {
            await onDelete(folder.id)
        } finally {
            setIsDeleting(false)
        }
    }

    return (
        <>
            <div
                className={cn(
                    "flex items-center gap-1 py-1.5 rounded cursor-pointer hover:bg-muted group",
                    isSelected && "bg-primary/10 text-primary"
                )}
                style={{ paddingLeft: `${8 + depth * 16}px`, paddingRight: '8px' }}
            >
                {/* Expand/collapse chevron */}
                {hasChildren ? (
                    <button
                        className="h-4 w-4 shrink-0 flex items-center justify-center"
                        onClick={(e) => {
                            e.stopPropagation()
                            onToggleExpand(folder.id)
                        }}
                    >
                        <ChevronRight className={cn(
                            "h-3 w-3 transition-transform",
                            isExpanded && "rotate-90"
                        )} />
                    </button>
                ) : (
                    <span className="h-4 w-4 shrink-0" />
                )}

                {/* Folder icon and name */}
                <div
                    className="flex items-center gap-2 flex-1 min-w-0"
                    onClick={() => onSelect(folder.id)}
                >
                    <FolderIcon className="h-4 w-4 shrink-0 text-primary" />
                    {isEditing ? (
                        <Input
                            value={editName}
                            onChange={e => setEditName(e.target.value)}
                            onBlur={handleRename}
                            onKeyDown={e => {
                                if (e.key === 'Enter') handleRename()
                                if (e.key === 'Escape') {
                                    setEditName(folder.name)
                                    setIsEditing(false)
                                }
                            }}
                            className="h-6 text-sm py-0"
                            autoFocus
                            onClick={e => e.stopPropagation()}
                        />
                    ) : (
                        <span className="text-sm truncate">{folder.name}</span>
                    )}
                </div>

                {/* Document count */}
                {documentCount > 0 && (
                    <span className="text-xs text-muted-foreground">
                        {documentCount}
                    </span>
                )}

                {/* Actions menu */}
                <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                        <Button
                            variant="ghost"
                            size="icon"
                            className="h-6 w-6 opacity-0 group-hover:opacity-100"
                            onClick={e => e.stopPropagation()}
                        >
                            <MoreHorizontal className="h-4 w-4" />
                        </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end">
                        <DropdownMenuItem onClick={() => setIsEditing(true)}>
                            <Pencil className="h-4 w-4 mr-2" />
                            Rename
                        </DropdownMenuItem>
                        {onShare && (
                            <DropdownMenuItem onClick={() => onShare(folder)}>
                                <Share2 className="h-4 w-4 mr-2" />
                                Share
                            </DropdownMenuItem>
                        )}
                        {onMove && (
                            <DropdownMenuItem onClick={() => onMove(folder)}>
                                <FolderInput className="h-4 w-4 mr-2" />
                                Move
                            </DropdownMenuItem>
                        )}
                        <DropdownMenuSeparator />
                        <DropdownMenuItem
                            onClick={handleDelete}
                            className="text-destructive"
                            disabled={isDeleting}
                        >
                            <Trash2 className="h-4 w-4 mr-2" />
                            {isDeleting ? 'Deleting...' : 'Delete'}
                        </DropdownMenuItem>
                    </DropdownMenuContent>
                </DropdownMenu>
            </div>

            {/* Render children when expanded */}
            {isExpanded && childFolders.map(child => (
                <FolderNode
                    key={child.id}
                    folder={child}
                    depth={depth + 1}
                    documentCount={folderDocCounts[child.id] || 0}
                    isSelected={child.id === selectedFolderId}
                    isExpanded={expandedFolders.has(child.id)}
                    hasChildren={(childFoldersMap[child.id]?.length ?? 0) > 0}
                    onSelect={onSelect}
                    onToggleExpand={onToggleExpand}
                    onRename={onRename}
                    onDelete={onDelete}
                    onShare={onShare}
                    onMove={onMove}
                    childFolders={childFoldersMap[child.id] || []}
                    childFoldersMap={childFoldersMap}
                    folderDocCounts={folderDocCounts}
                    expandedFolders={expandedFolders}
                    selectedFolderId={selectedFolderId}
                />
            ))}
        </>
    )
}
