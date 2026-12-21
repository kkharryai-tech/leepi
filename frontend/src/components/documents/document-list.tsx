import { useState, useMemo } from 'react'
import type { Document } from '@/stores/documents-store'
import { useDeleteDocument, useDownloadDocument, useUpdateDocument } from '@/hooks/mutations/use-document-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow
} from '@/components/ui/table'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
    FileText,
    MoreHorizontal,
    Download,
    Trash2,
    Pencil,
    File,
    FileImage,
    FileCode,
    FolderInput,
    Music,
    Video,
    ArrowUp,
    ArrowDown,
} from 'lucide-react'
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { format } from 'date-fns'
import { cn } from '@/lib/utils'

type SortField = 'name' | 'type' | 'size' | 'date'
type SortDirection = 'asc' | 'desc'

interface DocumentListProps {
    documents?: Document[]
    viewMode?: 'list' | 'grid'
    onMoveDocument?: (document: Document) => void
}

export function DocumentList({ documents: propDocs, viewMode = 'list', onMoveDocument }: DocumentListProps) {
    const { data: queryDocs = [], isLoading } = useDocumentsQuery()
    const deleteMutation = useDeleteDocument()
    const downloadMutation = useDownloadDocument()
    const updateMutation = useUpdateDocument()

    const documents = propDocs ?? queryDocs

    const [editingId, setEditingId] = useState<string | null>(null)
    const [editTitle, setEditTitle] = useState('')
    const [sortField, setSortField] = useState<SortField>('date')
    const [sortDirection, setSortDirection] = useState<SortDirection>('desc')

    const handleSort = (field: SortField) => {
        if (sortField === field) {
            setSortDirection(prev => prev === 'asc' ? 'desc' : 'asc')
        } else {
            setSortField(field)
            setSortDirection('asc')
        }
    }

    const sortedDocuments = useMemo(() => {
        const docs = [...documents]
        docs.sort((a, b) => {
            let cmp = 0
            switch (sortField) {
                case 'name':
                    cmp = (a.title || '').localeCompare(b.title || '')
                    break
                case 'type':
                    cmp = (getTypeLabel(a.fileType) || '').localeCompare(getTypeLabel(b.fileType) || '')
                    break
                case 'size':
                    cmp = (a.fileSize ?? 0) - (b.fileSize ?? 0)
                    break
                case 'date':
                    cmp = new Date(a.createdAt).getTime() - new Date(b.createdAt).getTime()
                    break
            }
            return sortDirection === 'asc' ? cmp : -cmp
        })
        return docs
    }, [documents, sortField, sortDirection])

    const handleRename = async (id: string) => {
        if (!editTitle.trim()) return
        await updateMutation.mutateAsync({ id, data: { title: editTitle } })
        setEditingId(null)
    }

    const startEditing = (doc: Document) => {
        setEditingId(doc.id)
        setEditTitle(doc.title)
    }

    const SortArrow = ({ field }: { field: SortField }) => {
        if (sortField !== field) return null
        return sortDirection === 'asc'
            ? <ArrowUp className="w-3 h-3 ml-1 inline" />
            : <ArrowDown className="w-3 h-3 ml-1 inline" />
    }

    if (isLoading) {
        return (
            <div className="space-y-4" data-testid="loading-skeleton">
                {[1, 2, 3].map((i) => (
                    <div key={i} className="h-12 bg-muted rounded animate-pulse" />
                ))}
            </div>
        )
    }

    if (documents.length === 0) {
        return null
    }

    if (viewMode === 'grid') {
        return (
            <div data-testid="document-grid" className="grid grid-cols-1 min-[400px]:grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3 bg-transparent">
                {sortedDocuments.map((doc) => (
                    <div
                        key={doc.id}
                        className="group relative rounded-lg border border-border bg-card p-3 hover:shadow-md hover:border-primary/20 transition-all"
                    >
                        <div className="flex flex-col items-center gap-2">
                            <div className="w-10 h-10 rounded-lg bg-muted flex items-center justify-center">
                                {getFileIcon(doc.fileType)}
                            </div>
                            {editingId === doc.id ? (
                                <div className="w-full flex items-center gap-1">
                                    <Input
                                        value={editTitle}
                                        onChange={(e) => setEditTitle(e.target.value)}
                                        className="h-7 text-xs"
                                        autoFocus
                                        onKeyDown={(e) => {
                                            if (e.key === 'Enter') handleRename(doc.id)
                                            if (e.key === 'Escape') setEditingId(null)
                                        }}
                                    />
                                </div>
                            ) : (
                                <span className="text-sm font-medium text-center truncate w-full" title={doc.title}>
                                    {doc.title}
                                </span>
                            )}
                            {doc.autoSummary && (
                                <p className="text-[11px] text-muted-foreground text-center line-clamp-2 w-full" title={doc.autoSummary}>
                                    {doc.autoSummary.length > 100 ? `${doc.autoSummary.slice(0, 100)}…` : doc.autoSummary}
                                </p>
                            )}
                            {doc.status === 'processing' && !doc.autoSummary && (
                                <div className="h-3 w-3/4 bg-muted rounded animate-pulse" />
                            )}
                            <div className="flex items-center gap-2 text-xs text-muted-foreground">
                                <span className={cn(
                                    "px-1.5 py-0.5 rounded-full text-[10px] font-medium",
                                    doc.status === 'completed' && "bg-green-500/20 text-green-400",
                                    doc.status === 'processing' && "bg-primary/20 text-primary",
                                    doc.status === 'failed' && "bg-red-500/20 text-red-400",
                                    doc.status === 'pending' && "bg-muted text-muted-foreground"
                                )}>
                                    {doc.status}
                                </span>
                                <span>
                                    {doc.fileSize != null && !isNaN(doc.fileSize)
                                        ? formatFileSize(doc.fileSize)
                                        : ''}
                                </span>
                            </div>
                        </div>
                        {/* Actions */}
                        <div className="absolute top-2 right-2 opacity-0 group-hover:opacity-100 transition-opacity">
                            <DropdownMenu>
                                <DropdownMenuTrigger asChild>
                                    <Button variant="ghost" size="icon" className="h-7 w-7" aria-label="Open menu">
                                        <MoreHorizontal className="w-3.5 h-3.5" />
                                    </Button>
                                </DropdownMenuTrigger>
                                <DropdownMenuContent align="end">
                                    <DropdownMenuItem onClick={() => downloadMutation.mutate({ id: doc.id, title: doc.title })} aria-label="Download document">
                                        <Download className="w-4 h-4 mr-2" />
                                        Download
                                    </DropdownMenuItem>
                                    <DropdownMenuItem onClick={() => startEditing(doc)}>
                                        <Pencil className="w-4 h-4 mr-2" />
                                        Rename
                                    </DropdownMenuItem>
                                    {onMoveDocument && (
                                        <DropdownMenuItem onClick={() => onMoveDocument(doc)}>
                                            <FolderInput className="w-4 h-4 mr-2" />
                                            Move to Folder
                                        </DropdownMenuItem>
                                    )}
                                    <DropdownMenuItem
                                        onClick={() => deleteMutation.mutate(doc.id)}
                                        className="text-destructive"
                                        aria-label="Delete document"
                                    >
                                        <Trash2 className="w-4 h-4 mr-2" />
                                        Delete
                                    </DropdownMenuItem>
                                </DropdownMenuContent>
                            </DropdownMenu>
                        </div>
                    </div>
                ))}
            </div>
        )
    }

    return (
        <>
        {/* Mobile card layout — visible below sm */}
        <div className="sm:hidden space-y-2" data-testid="document-cards-mobile">
            {sortedDocuments.map((doc) => (
                <div
                    key={doc.id}
                    className="flex items-center gap-3 p-3 rounded-lg border border-border bg-card"
                >
                    <div className="w-9 h-9 rounded-lg bg-muted flex items-center justify-center shrink-0">
                        {getFileIcon(doc.fileType)}
                    </div>
                    <div className="flex-1 min-w-0">
                        {editingId === doc.id ? (
                            <Input
                                value={editTitle}
                                onChange={(e) => setEditTitle(e.target.value)}
                                className="h-7 text-xs"
                                autoFocus
                                onKeyDown={(e) => {
                                    if (e.key === 'Enter') handleRename(doc.id)
                                    if (e.key === 'Escape') setEditingId(null)
                                }}
                            />
                        ) : (
                            <p className="text-sm font-medium text-foreground truncate">{doc.title}</p>
                        )}
                        <div className="flex items-center gap-1.5 text-xs text-muted-foreground mt-0.5">
                            <span>{getTypeLabel(doc.fileType)}</span>
                            <span>&middot;</span>
                            <span className={cn(
                                doc.status === 'completed' && "text-green-400",
                                doc.status === 'processing' && "text-primary",
                                doc.status === 'failed' && "text-red-400",
                            )}>
                                {doc.status}
                            </span>
                            {doc.fileSize != null && !isNaN(doc.fileSize) && (
                                <>
                                    <span>&middot;</span>
                                    <span>{formatFileSize(doc.fileSize)}</span>
                                </>
                            )}
                        </div>
                    </div>
                    <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                            <Button variant="ghost" size="icon" className="h-8 w-8 shrink-0" aria-label="Open menu">
                                <MoreHorizontal className="w-4 h-4" />
                            </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent align="end">
                            <DropdownMenuItem onClick={() => downloadMutation.mutate({ id: doc.id, title: doc.title })}>
                                <Download className="w-4 h-4 mr-2" />
                                Download
                            </DropdownMenuItem>
                            <DropdownMenuItem onClick={() => startEditing(doc)}>
                                <Pencil className="w-4 h-4 mr-2" />
                                Rename
                            </DropdownMenuItem>
                            {onMoveDocument && (
                                <DropdownMenuItem onClick={() => onMoveDocument(doc)}>
                                    <FolderInput className="w-4 h-4 mr-2" />
                                    Move to Folder
                                </DropdownMenuItem>
                            )}
                            <DropdownMenuItem
                                onClick={() => deleteMutation.mutate(doc.id)}
                                className="text-destructive"
                            >
                                <Trash2 className="w-4 h-4 mr-2" />
                                Delete
                            </DropdownMenuItem>
                        </DropdownMenuContent>
                    </DropdownMenu>
                </div>
            ))}
        </div>

        {/* Desktop table — hidden below sm */}
        <div className="hidden sm:block rounded-md border">
            <Table>
                <TableHeader>
                    <TableRow>
                        <TableHead className="w-[30px]"></TableHead>
                        <TableHead
                            className="cursor-pointer select-none hover:text-foreground"
                            onClick={() => handleSort('name')}
                        >
                            Name
                            <SortArrow field="name" />
                        </TableHead>
                        <TableHead
                            className="cursor-pointer select-none hover:text-foreground"
                            onClick={() => handleSort('type')}
                        >
                            Type
                            <SortArrow field="type" />
                        </TableHead>
                        <TableHead>Status</TableHead>
                        <TableHead
                            className="cursor-pointer select-none hover:text-foreground"
                            onClick={() => handleSort('size')}
                        >
                            Size
                            <SortArrow field="size" />
                        </TableHead>
                        <TableHead
                            className="cursor-pointer select-none hover:text-foreground"
                            onClick={() => handleSort('date')}
                        >
                            Date
                            <SortArrow field="date" />
                        </TableHead>
                        <TableHead className="w-[50px]"></TableHead>
                    </TableRow>
                </TableHeader>
                <TableBody>
                    {sortedDocuments.map((doc) => (
                        <TableRow key={doc.id}>
                            <TableCell>
                                {getFileIcon(doc.fileType)}
                            </TableCell>
                            <TableCell className="font-medium">
                                {editingId === doc.id ? (
                                    <div className="flex items-center gap-2">
                                        <Input
                                            value={editTitle}
                                            onChange={(e) => setEditTitle(e.target.value)}
                                            className="h-8"
                                            autoFocus
                                            onKeyDown={(e) => {
                                                if (e.key === 'Enter') handleRename(doc.id)
                                                if (e.key === 'Escape') setEditingId(null)
                                            }}
                                        />
                                        <Button size="sm" onClick={() => handleRename(doc.id)}>Save</Button>
                                    </div>
                                ) : (
                                    <div>
                                        <span>{doc.title}</span>
                                        {doc.autoSummary && (
                                            <p className="text-xs text-muted-foreground mt-0.5 line-clamp-1" title={doc.autoSummary}>
                                                {doc.autoSummary.length > 100 ? `${doc.autoSummary.slice(0, 100)}…` : doc.autoSummary}
                                            </p>
                                        )}
                                        {doc.status === 'processing' && !doc.autoSummary && (
                                            <div className="h-3 w-48 bg-muted rounded animate-pulse mt-0.5" />
                                        )}
                                    </div>
                                )}
                            </TableCell>
                            <TableCell>
                                <span className="text-xs text-muted-foreground">
                                    {getTypeLabel(doc.fileType)}
                                </span>
                            </TableCell>
                            <TableCell>
                                <span className={cn(
                                    "px-2 py-1 rounded-full text-xs font-medium",
                                    doc.status === 'completed' && "bg-green-500/20 text-green-400",
                                    doc.status === 'processing' && "bg-primary/20 text-primary",
                                    doc.status === 'failed' && "bg-red-500/20 text-red-400",
                                    doc.status === 'pending' && "bg-muted text-muted-foreground"
                                )}>
                                    {doc.status}
                                </span>
                            </TableCell>
                            <TableCell>
                                {doc.fileSize != null && !isNaN(doc.fileSize)
                                    ? formatFileSize(doc.fileSize)
                                    : '—'
                                }
                            </TableCell>
                            <TableCell>
                                {(() => {
                                    try {
                                        const date = new Date(doc.createdAt)
                                        if (isNaN(date.getTime())) return 'Invalid Date'
                                        return format(date, 'MMM d, yyyy')
                                    } catch {
                                        return 'Invalid Date'
                                    }
                                })()}
                            </TableCell>
                            <TableCell>
                                <DropdownMenu>
                                    <DropdownMenuTrigger asChild>
                                        <Button variant="ghost" size="icon" className="h-8 w-8" aria-label="Open menu">
                                            <MoreHorizontal className="w-4 h-4" />
                                        </Button>
                                    </DropdownMenuTrigger>
                                    <DropdownMenuContent align="end">
                                        <DropdownMenuItem onClick={() => downloadMutation.mutate({ id: doc.id, title: doc.title })} aria-label="Download document">
                                            <Download className="w-4 h-4 mr-2" />
                                            Download
                                        </DropdownMenuItem>
                                        <DropdownMenuItem onClick={() => startEditing(doc)}>
                                            <Pencil className="w-4 h-4 mr-2" />
                                            Rename
                                        </DropdownMenuItem>
                                        {onMoveDocument && (
                                            <DropdownMenuItem onClick={() => onMoveDocument(doc)}>
                                                <FolderInput className="w-4 h-4 mr-2" />
                                                Move to Folder
                                            </DropdownMenuItem>
                                        )}
                                        <DropdownMenuItem
                                            onClick={() => deleteMutation.mutate(doc.id)}
                                            className="text-destructive"
                                            aria-label="Delete document"
                                        >
                                            <Trash2 className="w-4 h-4 mr-2" />
                                            Delete
                                        </DropdownMenuItem>
                                    </DropdownMenuContent>
                                </DropdownMenu>
                            </TableCell>
                        </TableRow>
                    ))}
                </TableBody>
            </Table>
        </div>
        </>
    )
}

function getFileIcon(type: string) {
    if (!type) return <File className="w-4 h-4 text-muted-foreground" />
    if (type.includes('pdf')) return <FileText className="w-4 h-4 text-red-400" />
    if (type.includes('image')) return <FileImage className="w-4 h-4 text-primary" />
    if (type.includes('audio')) return <Music className="w-4 h-4 text-green-500" />
    if (type.includes('video')) return <Video className="w-4 h-4 text-blue-500" />
    if (type.includes('code') || type.includes('json')) return <FileCode className="w-4 h-4 text-yellow-400" />
    return <File className="w-4 h-4 text-muted-foreground" />
}

function getTypeLabel(type: string): string {
    if (!type) return 'File'
    if (type.includes('pdf')) return 'PDF'
    if (type.includes('image')) return 'Image'
    if (type.includes('audio')) return 'Audio'
    if (type.includes('video')) return 'Video'
    if (type.includes('spreadsheet') || type.includes('excel') || type.includes('csv')) return 'Spreadsheet'
    if (type.includes('presentation') || type.includes('powerpoint')) return 'Slides'
    if (type.includes('word') || type.includes('document')) return 'Document'
    if (type.includes('code') || type.includes('json') || type.includes('xml')) return 'Code'
    if (type.includes('text') || type.includes('plain')) return 'Text'
    if (type.includes('html')) return 'Web'
    return 'File'
}

function formatFileSize(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}
