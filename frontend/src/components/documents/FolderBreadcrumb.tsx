import { Folder } from '@/stores/documents-store'
import { ChevronRight, Home, Folder as FolderIcon } from 'lucide-react'
import { cn } from '@/lib/utils'

interface FolderBreadcrumbProps {
    folders: Folder[]
    currentFolder?: Folder | null
    onNavigate: (folderId: string | null) => void
    className?: string
}

export function FolderBreadcrumb({
    folders,
    currentFolder,
    onNavigate,
    className
}: FolderBreadcrumbProps) {
    // Build breadcrumb path: Home -> ancestors -> current
    // Filter out the default "All Documents" folder from ancestors to avoid
    // showing "All Documents > All Documents" (we already have a Home crumb)
    const nonDefaultFolders = folders.filter(f => !f.isDefault)
    const showCurrentFolder = currentFolder
        && !currentFolder.isDefault
        && !nonDefaultFolders.find(f => f.id === currentFolder.id)
    const breadcrumbItems = [
        { id: null, name: 'All Documents', isHome: true },
        ...nonDefaultFolders.map(f => ({ id: f.id, name: f.name, isHome: false })),
        ...(showCurrentFolder
            ? [{ id: currentFolder.id, name: currentFolder.name, isHome: false }]
            : [])
    ]

    if (breadcrumbItems.length <= 1) {
        return null
    }

    return (
        <nav
            className={cn(
                "flex items-center gap-1 text-sm text-muted-foreground",
                className
            )}
            aria-label="Breadcrumb"
        >
            {breadcrumbItems.map((item, index) => {
                const isLast = index === breadcrumbItems.length - 1

                return (
                    <div key={item.id ?? 'home'} className="flex items-center">
                        {index > 0 && (
                            <ChevronRight className="h-4 w-4 mx-1 text-muted-foreground/50" />
                        )}
                        <button
                            onClick={() => !isLast && onNavigate(item.id)}
                            disabled={isLast}
                            className={cn(
                                "flex items-center gap-1.5 px-2 py-1 rounded transition-colors",
                                isLast
                                    ? "text-foreground font-medium cursor-default"
                                    : "hover:bg-muted hover:text-foreground"
                            )}
                        >
                            {item.isHome ? (
                                <Home className="h-4 w-4" />
                            ) : (
                                <FolderIcon className="h-4 w-4" />
                            )}
                            <span className="max-w-[150px] truncate">{item.name}</span>
                        </button>
                    </div>
                )
            })}
        </nav>
    )
}
