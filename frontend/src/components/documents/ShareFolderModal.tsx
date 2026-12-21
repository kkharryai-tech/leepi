import { useState } from 'react'
import { getErrorMessage } from '@/lib/error-utils'
import type { Folder, FolderShare, SharePermission } from '@/stores/documents-store'
import { useFolderSharesQuery } from '@/hooks/queries/use-documents-queries'
import { useShareFolder, useUpdateSharePermission, useRevokeShare } from '@/hooks/mutations/use-document-mutations'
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
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from '@/components/ui/select'
import { Users, X, Loader2, UserPlus } from 'lucide-react'
import { cn } from '@/lib/utils'
import api from '@/lib/api'

interface ShareFolderModalProps {
    folder: Folder | null
    isOpen: boolean
    onClose: () => void
}

export function ShareFolderModal({ folder, isOpen, onClose }: ShareFolderModalProps) {
    const folderId = folder && isOpen ? folder.id : null
    const { data: folderShares = [], isLoading: sharesLoading } = useFolderSharesQuery(folderId)
    const shareFolderMutation = useShareFolder()
    const updatePermissionMutation = useUpdateSharePermission()
    const revokeShareMutation = useRevokeShare()

    const [email, setEmail] = useState('')
    const [permission, setPermission] = useState<SharePermission>('viewer')
    const [isSharing, setIsSharing] = useState(false)
    const [error, setError] = useState<string | null>(null)
    const [searchingUser, setSearchingUser] = useState(false)

    const handleShare = async () => {
        if (!folder || !email.trim()) return

        setIsSharing(true)
        setError(null)

        try {
            // First, find user by email
            setSearchingUser(true)
            const userResponse = await api.get(`/users/by-email?email=${encodeURIComponent(email.trim())}`)
            setSearchingUser(false)

            const userId = userResponse.data.id

            // Share the folder
            await shareFolderMutation.mutateAsync({ folderId: folder.id, userId, permission })
            setEmail('')
            setPermission('viewer')
        } catch (err: any) {
            setSearchingUser(false)
            if (err.response?.status === 404) {
                setError('User not found. They must have an account to be added.')
            } else if (err.response?.status === 402) {
                setError('Sharing limit reached. Upgrade your plan for more collaborators.')
            } else {
                setError(getErrorMessage(err, 'Failed to share folder'))
            }
        } finally {
            setIsSharing(false)
        }
    }

    const handlePermissionChange = async (share: FolderShare, newPermission: SharePermission) => {
        if (!folder) return
        try {
            await updatePermissionMutation.mutateAsync({ folderId: folder.id, userId: share.sharedWithUserId, permission: newPermission })
        } catch (err: any) {
            setError(getErrorMessage(err, 'Failed to update permission'))
        }
    }

    const handleRevoke = async (share: FolderShare) => {
        if (!folder) return
        try {
            await revokeShareMutation.mutateAsync({ folderId: folder.id, userId: share.sharedWithUserId })
        } catch (err: any) {
            setError(getErrorMessage(err, 'Failed to revoke access'))
        }
    }

    if (!folder) return null

    return (
        <Dialog open={isOpen} onOpenChange={onClose}>
            <DialogContent className="sm:max-w-md">
                <DialogHeader>
                    <DialogTitle className="flex items-center gap-2">
                        <Users className="h-5 w-5" />
                        Share "{folder.name}"
                    </DialogTitle>
                    <DialogDescription>
                        Add people to collaborate on this folder and its documents.
                    </DialogDescription>
                </DialogHeader>

                <div className="space-y-4 py-4">
                    {/* Add person form */}
                    <div className="space-y-2">
                        <div className="flex gap-2">
                            <Input
                                placeholder="Enter email address"
                                type="email"
                                value={email}
                                onChange={e => {
                                    setEmail(e.target.value)
                                    setError(null)
                                }}
                                className="flex-1"
                                disabled={isSharing}
                            />
                            <Select
                                value={permission}
                                onValueChange={(v: SharePermission) => setPermission(v)}
                                disabled={isSharing}
                            >
                                <SelectTrigger className="w-28">
                                    <SelectValue />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="viewer">Viewer</SelectItem>
                                    <SelectItem value="editor">Editor</SelectItem>
                                </SelectContent>
                            </Select>
                            <Button
                                onClick={handleShare}
                                disabled={!email.trim() || isSharing}
                            >
                                {isSharing ? (
                                    <Loader2 className="h-4 w-4 animate-spin" />
                                ) : (
                                    <UserPlus className="h-4 w-4" />
                                )}
                            </Button>
                        </div>
                        {error && (
                            <p className="text-sm text-destructive">{error}</p>
                        )}
                        <p className="text-xs text-muted-foreground">
                            <strong>Viewer:</strong> Can view documents &nbsp;|&nbsp;
                            <strong>Editor:</strong> Can add/remove documents
                        </p>
                    </div>

                    {/* Current shares */}
                    <div className="border rounded-lg divide-y">
                        {sharesLoading ? (
                            <div className="p-4 text-center text-muted-foreground">
                                <Loader2 className="h-4 w-4 animate-spin mx-auto mb-2" />
                                Loading...
                            </div>
                        ) : folderShares.length === 0 ? (
                            <div className="p-4 text-center text-muted-foreground text-sm">
                                This folder is not shared with anyone yet.
                            </div>
                        ) : (
                            folderShares.map(share => (
                                <ShareItem
                                    key={share.id}
                                    share={share}
                                    onPermissionChange={handlePermissionChange}
                                    onRevoke={handleRevoke}
                                />
                            ))
                        )}
                    </div>
                </div>

                <DialogFooter>
                    <Button variant="outline" onClick={onClose}>
                        Done
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    )
}

interface ShareItemProps {
    share: FolderShare
    onPermissionChange: (share: FolderShare, permission: SharePermission) => void
    onRevoke: (share: FolderShare) => void
}

function ShareItem({ share, onPermissionChange, onRevoke }: ShareItemProps) {
    const initials = (share.sharedWithName || share.sharedWithEmail)
        .substring(0, 2)
        .toUpperCase()

    return (
        <div className="flex items-center gap-3 p-3">
            {/* Avatar placeholder */}
            <div className="h-8 w-8 rounded-full bg-primary/20 text-primary flex items-center justify-center text-sm font-medium">
                {initials}
            </div>

            {/* User info */}
            <div className="flex-1 min-w-0">
                <p className="text-sm font-medium truncate">
                    {share.sharedWithName || share.sharedWithEmail}
                </p>
                {share.sharedWithName && (
                    <p className="text-xs text-muted-foreground truncate">
                        {share.sharedWithEmail}
                    </p>
                )}
            </div>

            {/* Permission selector */}
            <Select
                value={share.permission}
                onValueChange={(v: SharePermission) => onPermissionChange(share, v)}
            >
                <SelectTrigger className="w-24 h-8">
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    <SelectItem value="viewer">Viewer</SelectItem>
                    <SelectItem value="editor">Editor</SelectItem>
                </SelectContent>
            </Select>

            {/* Remove button */}
            <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8 text-muted-foreground hover:text-destructive"
                onClick={() => onRevoke(share)}
            >
                <X className="h-4 w-4" />
            </Button>
        </div>
    )
}
