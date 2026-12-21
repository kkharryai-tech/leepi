import { useState } from 'react'
import type { Folder, Document } from '@/stores/documents-store'
import { useFolderTreeQuery } from '@/hooks/queries/use-documents-queries'
import { useMoveDocument, useMoveFolder } from '@/hooks/mutations/use-document-mutations'
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import {
    Folder as FolderIcon,
    FolderInput,
    Loader2
} from 'lucide-react'
import { cn } from '@/lib/utils'

type MoveTarget = {
    type: 'document'
    document: Document
} | {
    type: 'folder'
    folder: Folder
}

interface MoveToFolderModalProps {
    target: MoveTarget | null
    isOpen: boolean
    onClose: () => void
}

export function MoveToFolderModal({ target, isOpen, onClose }: MoveToFolderModalProps) {
    const { data: folderTree = [] } = useFolderTreeQuery()
    const moveDocumentMutation = useMoveDocument()
    const moveFolderMutation = useMoveFolder()

    const [selectedFolderId, setSelectedFolderId] = useState<string | null>(null)
    const [isMoving, setIsMoving] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const handleMove = async () => {
        if (!target) return

        setIsMoving(true)
        setError(null)

        try {
            if (target.type === 'document') {
                if (!selectedFolderId) {
                    setError('Please select a folder')
                    setIsMoving(false)
                    return
                }
                await moveDocumentMutation.mutateAsync({ documentId: target.document.id, folderId: selectedFolderId })
            } else {
                await moveFolderMutation.mutateAsync({ folderId: target.folder.id, newParentId: selectedFolderId })
            }
            onClose()
        } catch (err: any) {
            const detail = err.response?.data?.detail
            setError(typeof detail === 'string' ? detail : 'Failed to move')
        } finally {
            setIsMoving(false)
        }
    }

    const getDisabledFolders = (): Set<string> => {
        const disabled = new Set<string>()

        if (target?.type === 'folder') {
            // Can't move folder into itself
            disabled.add(target.folder.id)
        } else if (target?.type === 'document') {
            // Can't move document to its current folder
            if (target.document.folderId) {
                disabled.add(target.document.folderId)
            }
        }

        return disabled
    }

    const disabledFolders = getDisabledFolders()

    if (!target) return null

    const title = target.type === 'document'
        ? `Move "${target.document.title}"`
        : `Move "${target.folder.name}"`

    const description = target.type === 'document'
        ? 'Select a folder to move this document to.'
        : 'Select a destination folder.'

    return (
        <Dialog open={isOpen} onOpenChange={onClose}>
            <DialogContent className="sm:max-w-md">
                <DialogHeader>
                    <DialogTitle className="flex items-center gap-2">
                        <FolderInput className="h-5 w-5" />
                        {title}
                    </DialogTitle>
                    <DialogDescription>{description}</DialogDescription>
                </DialogHeader>

                <div className="py-4">
                    <div className="border rounded-lg max-h-[300px] overflow-y-auto">
                        {/* My Folders — filter out default "All Documents" folder */}
                        {(() => {
                            const userFolders = folderTree.filter(f => !f.isDefault)
                            if (userFolders.length === 0) {
                                return (
                                    <div className="p-4 text-center text-muted-foreground text-sm">
                                        No folders available. Create a folder first.
                                    </div>
                                )
                            }
                            return (
                                <div>
                                    <div className="px-3 py-2 text-xs font-semibold text-muted-foreground uppercase bg-muted/50">
                                        My Folders
                                    </div>
                                    {userFolders.map(folder => {
                                        const isSelected = folder.id === selectedFolderId
                                        const isDisabled = disabledFolders.has(folder.id)

                                        return (
                                            <button
                                                key={folder.id}
                                                className={cn(
                                                    "w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-muted transition-colors",
                                                    isSelected && "bg-primary/10 text-primary",
                                                    isDisabled && "opacity-50 cursor-not-allowed hover:bg-transparent"
                                                )}
                                                onClick={() => !isDisabled && setSelectedFolderId(folder.id)}
                                                disabled={isDisabled}
                                            >
                                                <FolderIcon className="h-4 w-4 text-primary" />
                                                <span className="text-sm truncate">{folder.name}</span>
                                                {folder.documentCount > 0 && (
                                                    <span className="text-xs text-muted-foreground ml-auto">
                                                        {folder.documentCount}
                                                    </span>
                                                )}
                                                {isDisabled && (
                                                    <span className="text-xs text-muted-foreground ml-auto">(current)</span>
                                                )}
                                            </button>
                                        )
                                    })}
                                </div>
                            )
                        })()}
                    </div>

                    {error && (
                        <p className="mt-2 text-sm text-destructive">{error}</p>
                    )}
                </div>

                <DialogFooter>
                    <Button variant="outline" onClick={onClose} disabled={isMoving}>
                        Cancel
                    </Button>
                    <Button
                        onClick={handleMove}
                        disabled={isMoving || (target.type === 'document' && !selectedFolderId)}
                    >
                        {isMoving ? (
                            <>
                                <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                                Moving...
                            </>
                        ) : (
                            'Move Here'
                        )}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    )
}
