"use client"

import { useEffect, useState } from "react"
import { useSuperuserUsersQuery, type SuperuserUser } from "@/hooks/queries/use-admin"
import { useAdminUpdateUser, useAdminDeleteUser } from "@/hooks/mutations/use-admin-mutations"
import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuLabel,
    DropdownMenuSeparator,
    DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from "@/components/ui/dialog"
import { Search, MoreHorizontal, ShieldCheck, ShieldOff, UserX, ChevronLeft, ChevronRight } from "lucide-react"

/**
 * Superuser-only user management — shows ALL users system-wide.
 * Supports search, pagination, toggle active/superuser, and delete.
 *
 * @returns The superuser users management component
 */
export function SuperuserUsers() {
    const [page, setPage] = useState(1)
    const [search, setSearch] = useState("")
    const [debouncedSearch, setDebouncedSearch] = useState<string | undefined>(undefined)
    const [deleteTarget, setDeleteTarget] = useState<SuperuserUser | null>(null)

    const { data, isLoading } = useSuperuserUsersQuery(page, debouncedSearch, true)
    const updateMutation = useAdminUpdateUser()
    const deleteMutation = useAdminDeleteUser()

    // Debounce search (500ms)
    useEffect(() => {
        const timer = setTimeout(() => {
            setDebouncedSearch(search || undefined)
            setPage(1)
        }, 500)
        return () => clearTimeout(timer)
    }, [search])

    const handleToggleActive = async (user: SuperuserUser) => {
        await updateMutation.mutateAsync({
            userId: user.id,
            data: { is_active: !user.isActive },
        })
    }

    const handleToggleSuperuser = async (user: SuperuserUser) => {
        await updateMutation.mutateAsync({
            userId: user.id,
            data: { is_superuser: !user.isSuperuser },
        })
    }

    const handleDelete = async () => {
        if (deleteTarget) {
            await deleteMutation.mutateAsync(deleteTarget.id)
            setDeleteTarget(null)
        }
    }

    const total = data?.total ?? 0
    const totalPages = data?.pages ?? 0
    const users = data?.items ?? []

    if (isLoading && !data) {
        return (
            <div className="space-y-6">
                <h2 className="text-2xl font-bold text-foreground">All Users</h2>
                <Card>
                    <CardContent className="flex h-32 items-center justify-center">
                        <p className="text-muted-foreground">Loading users...</p>
                    </CardContent>
                </Card>
            </div>
        )
    }

    return (
        <div className="space-y-6">
            {/* Header */}
            <div className="flex items-center gap-3">
                <h2 className="text-2xl font-bold text-foreground">All Users</h2>
                <Badge variant="secondary">{total}</Badge>
            </div>

            {/* Search */}
            <div className="relative w-72">
                <Search className="absolute left-2 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                    placeholder="Search by email..."
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="pl-8"
                />
            </div>

            {/* Table */}
            <div className="rounded-md border">
                <Table>
                    <TableHeader>
                        <TableRow>
                            <TableHead>Email</TableHead>
                            <TableHead>Status</TableHead>
                            <TableHead>Verified</TableHead>
                            <TableHead>Role</TableHead>
                            <TableHead>Created</TableHead>
                            <TableHead className="text-right">Actions</TableHead>
                        </TableRow>
                    </TableHeader>
                    <TableBody>
                        {users.map((user) => (
                            <TableRow key={user.id}>
                                <TableCell className="font-medium">
                                    <div>
                                        {user.fullName && (
                                            <div className="text-sm">{user.fullName}</div>
                                        )}
                                        <div className="text-muted-foreground text-xs">{user.email}</div>
                                    </div>
                                </TableCell>
                                <TableCell>
                                    <Badge variant={user.isActive ? "default" : "destructive"}>
                                        {user.isActive ? "Active" : "Inactive"}
                                    </Badge>
                                </TableCell>
                                <TableCell>
                                    {user.isVerified ? (
                                        <span className="text-green-600">&#10003;</span>
                                    ) : (
                                        <span className="text-muted-foreground">&#10007;</span>
                                    )}
                                </TableCell>
                                <TableCell>
                                    {user.isSuperuser && (
                                        <Badge className="bg-orange-500/10 text-orange-600 border-orange-500/20">
                                            Superuser
                                        </Badge>
                                    )}
                                </TableCell>
                                <TableCell className="text-muted-foreground text-sm">
                                    {new Date(user.createdAt).toLocaleDateString()}
                                </TableCell>
                                <TableCell className="text-right">
                                    <DropdownMenu>
                                        <DropdownMenuTrigger asChild>
                                            <Button variant="ghost" className="h-8 w-8 p-0">
                                                <span className="sr-only">Open menu</span>
                                                <MoreHorizontal className="h-4 w-4" />
                                            </Button>
                                        </DropdownMenuTrigger>
                                        <DropdownMenuContent align="end">
                                            <DropdownMenuLabel>Actions</DropdownMenuLabel>
                                            <DropdownMenuItem onClick={() => handleToggleActive(user)}>
                                                {user.isActive ? (
                                                    <><ShieldOff className="mr-2 h-4 w-4" /> Deactivate</>
                                                ) : (
                                                    <><ShieldCheck className="mr-2 h-4 w-4" /> Activate</>
                                                )}
                                            </DropdownMenuItem>
                                            <DropdownMenuItem onClick={() => handleToggleSuperuser(user)}>
                                                {user.isSuperuser ? (
                                                    <><ShieldOff className="mr-2 h-4 w-4" /> Remove Superuser</>
                                                ) : (
                                                    <><ShieldCheck className="mr-2 h-4 w-4" /> Make Superuser</>
                                                )}
                                            </DropdownMenuItem>
                                            <DropdownMenuSeparator />
                                            <DropdownMenuItem
                                                className="text-destructive"
                                                onClick={() => setDeleteTarget(user)}
                                            >
                                                <UserX className="mr-2 h-4 w-4" />
                                                Delete User
                                            </DropdownMenuItem>
                                        </DropdownMenuContent>
                                    </DropdownMenu>
                                </TableCell>
                            </TableRow>
                        ))}
                        {users.length === 0 && (
                            <TableRow>
                                <TableCell colSpan={6} className="h-24 text-center">
                                    <p className="text-muted-foreground">No users found.</p>
                                </TableCell>
                            </TableRow>
                        )}
                    </TableBody>
                </Table>
            </div>

            {/* Pagination */}
            {totalPages > 1 && (
                <div className="flex items-center justify-between">
                    <p className="text-sm text-muted-foreground">
                        Page {page} of {totalPages}
                    </p>
                    <div className="flex gap-2">
                        <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setPage((p) => Math.max(1, p - 1))}
                            disabled={page <= 1}
                        >
                            <ChevronLeft className="h-4 w-4 mr-1" />
                            Previous
                        </Button>
                        <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                            disabled={page >= totalPages}
                        >
                            Next
                            <ChevronRight className="h-4 w-4 ml-1" />
                        </Button>
                    </div>
                </div>
            )}

            {/* Delete Confirmation Dialog */}
            <Dialog open={!!deleteTarget} onOpenChange={(open) => !open && setDeleteTarget(null)}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>Delete User</DialogTitle>
                        <DialogDescription>
                            Are you sure you want to delete {deleteTarget?.email}? This action cannot be undone.
                        </DialogDescription>
                    </DialogHeader>
                    <DialogFooter>
                        <Button variant="outline" onClick={() => setDeleteTarget(null)}>
                            Cancel
                        </Button>
                        <Button variant="destructive" onClick={handleDelete}>
                            Delete
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    )
}
