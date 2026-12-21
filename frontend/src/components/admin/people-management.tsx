"use client"

import { useEffect, useState } from "react"
import { useUsersQuery, useTeamsQuery, type User, type Team } from "@/hooks/queries/use-admin"
import {
    useCreateUser, useUpdateUser, useDeleteUser,
    useCreateTeam, useUpdateTeam, useDeleteTeam,
} from "@/hooks/mutations/use-admin-mutations"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { Badge } from "@/components/ui/badge"
import { Textarea } from "@/components/ui/textarea"
import { Search, MoreHorizontal, Edit, Trash2, Plus, Users } from "lucide-react"
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
    DialogTrigger,
} from "@/components/ui/dialog"
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuLabel,
    DropdownMenuSeparator,
    DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
    Select,
    SelectContent,
    SelectItem,
    SelectTrigger,
    SelectValue,
} from "@/components/ui/select"

interface PeopleManagementProps {
    org: { id: string; name: string } | null
}

/**
 * People management component with Members and Teams tabs.
 * Consolidates user and team management into a single view.
 */
export function PeopleManagement({ org }: PeopleManagementProps) {
    // Members state
    const [search, setSearch] = useState("")
    const [debouncedSearch, setDebouncedSearch] = useState("")
    const [isInviteOpen, setIsInviteOpen] = useState(false)
    const [isEditUserOpen, setIsEditUserOpen] = useState(false)
    const [selectedUser, setSelectedUser] = useState<User | null>(null)
    const [inviteData, setInviteData] = useState({ email: "", role: "member" })
    const [editRole, setEditRole] = useState("member")

    // Teams state
    const [isAddTeamOpen, setIsAddTeamOpen] = useState(false)
    const [isEditTeamOpen, setIsEditTeamOpen] = useState(false)
    const [selectedTeam, setSelectedTeam] = useState<Team | null>(null)
    const [teamFormData, setTeamFormData] = useState({ name: "", description: "" })

    // TanStack Query hooks (auto-fetch)
    const { data: users = [], isLoading, error } = useUsersQuery(1, debouncedSearch || undefined)
    const { data: teams = [] } = useTeamsQuery(org?.id)

    // Mutation hooks
    const createUserMutation = useCreateUser()
    const updateUserMutation = useUpdateUser()
    const deleteUserMutation = useDeleteUser()
    const createTeamMutation = useCreateTeam()
    const updateTeamMutation = useUpdateTeam()
    const deleteTeamMutation = useDeleteTeam()

    // Debounce search value
    useEffect(() => {
        const timer = setTimeout(() => {
            setDebouncedSearch(search)
        }, 500)
        return () => clearTimeout(timer)
    }, [search])

    // Member handlers
    const handleInvite = async () => {
        await createUserMutation.mutateAsync({ email: inviteData.email, role: inviteData.role } as Partial<User>)
        setIsInviteOpen(false)
        setInviteData({ email: "", role: "member" })
    }

    const handleEditUserClick = (user: User) => {
        setSelectedUser(user)
        setEditRole(user.role || "member")
        setIsEditUserOpen(true)
    }

    const handleSaveRole = async () => {
        if (selectedUser) {
            await updateUserMutation.mutateAsync({ userId: selectedUser.id, data: { role: editRole, orgId: selectedUser.orgId } })
            setIsEditUserOpen(false)
            setSelectedUser(null)
        }
    }

    const handleDeleteUser = async (userId: string) => {
        if (confirm("Are you sure you want to remove this member?")) {
            await deleteUserMutation.mutateAsync(userId)
        }
    }

    // Team handlers
    const handleAddTeam = async () => {
        if (org && teamFormData.name.trim()) {
            await createTeamMutation.mutateAsync({ orgId: org.id, name: teamFormData.name, description: teamFormData.description || undefined })
        }
        setIsAddTeamOpen(false)
        setTeamFormData({ name: "", description: "" })
    }

    const handleEditTeamClick = (team: Team) => {
        setSelectedTeam(team)
        setTeamFormData({ name: team.name, description: team.description || "" })
        setIsEditTeamOpen(true)
    }

    const handleUpdateTeam = async () => {
        if (org && selectedTeam && teamFormData.name.trim()) {
            await updateTeamMutation.mutateAsync({
                orgId: org.id, teamId: selectedTeam.id, data: {
                    name: teamFormData.name,
                    description: teamFormData.description || undefined
                }
            })
        }
        setIsEditTeamOpen(false)
        setSelectedTeam(null)
        setTeamFormData({ name: "", description: "" })
    }

    const handleDeleteTeam = async (teamId: string) => {
        if (org && confirm("Are you sure you want to delete this team?")) {
            await deleteTeamMutation.mutateAsync({ orgId: org.id, teamId })
        }
    }

    const getRoleBadge = (user: User) => {
        const role = user.role || "member"
        const isHighRole = role === "owner" || role === "admin"
        return (
            <Badge variant={isHighRole ? "default" : "secondary"}>
                {role.charAt(0).toUpperCase() + role.slice(1)}
            </Badge>
        )
    }

    if (!org) {
        return (
            <div className="flex flex-col items-center justify-center h-40 gap-2">
                <div className="text-muted-foreground">No organization found</div>
            </div>
        )
    }

    return (
        <Tabs defaultValue="members" className="space-y-4">
            <TabsList>
                <TabsTrigger value="members">Members</TabsTrigger>
                <TabsTrigger value="teams">Teams</TabsTrigger>
            </TabsList>

            {/* Members Tab */}
            <TabsContent value="members" className="space-y-4">
                <div className="flex items-center justify-between">
                    <div className="relative w-72">
                        <Search className="absolute left-2 top-2.5 h-4 w-4 text-muted-foreground" />
                        <Input
                            placeholder="Search members..."
                            value={search}
                            onChange={(e) => setSearch(e.target.value)}
                            className="pl-8"
                        />
                    </div>
                    <Dialog open={isInviteOpen} onOpenChange={setIsInviteOpen}>
                        <DialogTrigger asChild>
                            <Button>
                                <Plus className="mr-2 h-4 w-4" />
                                Invite User
                            </Button>
                        </DialogTrigger>
                        <DialogContent>
                            <DialogHeader>
                                <DialogTitle>Invite User</DialogTitle>
                                <DialogDescription>
                                    Send an invitation to join your organization.
                                </DialogDescription>
                            </DialogHeader>
                            <div className="grid gap-4 py-4">
                                <div className="grid grid-cols-4 items-center gap-4">
                                    <Label htmlFor="email" className="text-right">Email</Label>
                                    <Input
                                        id="email"
                                        value={inviteData.email}
                                        onChange={(e) => setInviteData({ ...inviteData, email: e.target.value })}
                                        className="col-span-3"
                                        placeholder="user@example.com"
                                    />
                                </div>
                                <div className="grid grid-cols-4 items-center gap-4">
                                    <Label htmlFor="role" className="text-right">Role</Label>
                                    <Select
                                        value={inviteData.role}
                                        onValueChange={(v) => setInviteData({ ...inviteData, role: v })}
                                    >
                                        <SelectTrigger className="col-span-3">
                                            <SelectValue placeholder="Select a role" />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="admin">Admin</SelectItem>
                                            <SelectItem value="member">Member</SelectItem>
                                            <SelectItem value="viewer">Viewer</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                            </div>
                            <DialogFooter>
                                <Button onClick={handleInvite}>Send Invitation</Button>
                            </DialogFooter>
                        </DialogContent>
                    </Dialog>
                </div>

                <div className="rounded-md border border-primary/20 bg-primary/5 px-4 py-3">
                    <p className="text-sm text-muted-foreground">
                        Manage who has access to your organization. Invite team members by email, assign roles
                        to control permissions, or remove members who no longer need access.
                    </p>
                </div>

                {error && (
                    <div className="rounded-md border-l-2 border-destructive bg-card p-3 shadow-sm">
                        <p className="text-sm text-destructive font-medium">{error.message}</p>
                    </div>
                )}

                <div className="rounded-md border">
                    <Table>
                        <TableHeader>
                            <TableRow>
                                <TableHead>Name</TableHead>
                                <TableHead>Email</TableHead>
                                <TableHead>Role</TableHead>
                                <TableHead className="text-right">Actions</TableHead>
                            </TableRow>
                        </TableHeader>
                        <TableBody>
                            {users.map((user) => (
                                <TableRow key={user.id}>
                                    <TableCell className="font-medium text-foreground">
                                        {user.profile?.fullName || user.email}
                                    </TableCell>
                                    <TableCell className="text-muted-foreground/80">{user.email}</TableCell>
                                    <TableCell>{getRoleBadge(user)}</TableCell>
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
                                                <DropdownMenuItem onClick={() => handleEditUserClick(user)}>
                                                    <Edit className="mr-2 h-4 w-4" />
                                                    Change Role
                                                </DropdownMenuItem>
                                                <DropdownMenuSeparator />
                                                <DropdownMenuItem
                                                    className="text-destructive"
                                                    onClick={() => handleDeleteUser(user.id)}
                                                >
                                                    <Trash2 className="mr-2 h-4 w-4" />
                                                    Remove
                                                </DropdownMenuItem>
                                            </DropdownMenuContent>
                                        </DropdownMenu>
                                    </TableCell>
                                </TableRow>
                            ))}
                            {!isLoading && users.length === 0 && !error && (
                                <TableRow>
                                    <TableCell colSpan={4} className="h-24 text-center">
                                        <p className="text-muted-foreground">No members yet.</p>
                                    </TableCell>
                                </TableRow>
                            )}
                        </TableBody>
                    </Table>
                </div>
            </TabsContent>

            {/* Teams Tab */}
            <TabsContent value="teams" className="space-y-4">
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between">
                        <div>
                            <CardTitle>Teams</CardTitle>
                            <CardDescription>
                                Manage teams and their members within {org.name}.
                            </CardDescription>
                        </div>
                        <Dialog open={isAddTeamOpen} onOpenChange={setIsAddTeamOpen}>
                            <DialogTrigger asChild>
                                <Button size="sm">
                                    <Plus className="mr-2 h-4 w-4" />
                                    Add Team
                                </Button>
                            </DialogTrigger>
                            <DialogContent>
                                <DialogHeader>
                                    <DialogTitle>Create New Team</DialogTitle>
                                    <DialogDescription>
                                        Add a new team to your organization.
                                    </DialogDescription>
                                </DialogHeader>
                                <div className="grid gap-4 py-4">
                                    <div className="grid gap-2">
                                        <Label htmlFor="team-name">Name</Label>
                                        <Input
                                            id="team-name"
                                            value={teamFormData.name}
                                            onChange={(e) => setTeamFormData({ ...teamFormData, name: e.target.value })}
                                        />
                                    </div>
                                    <div className="grid gap-2">
                                        <Label htmlFor="team-desc">Description</Label>
                                        <Textarea
                                            id="team-desc"
                                            value={teamFormData.description}
                                            onChange={(e) => setTeamFormData({ ...teamFormData, description: e.target.value })}
                                            placeholder="Optional description for this team"
                                        />
                                    </div>
                                </div>
                                <DialogFooter>
                                    <Button onClick={handleAddTeam}>Create Team</Button>
                                </DialogFooter>
                            </DialogContent>
                        </Dialog>
                    </CardHeader>
                    <CardContent>
                        <Table>
                            <TableHeader>
                                <TableRow>
                                    <TableHead>Name</TableHead>
                                    <TableHead>Description</TableHead>
                                    <TableHead>Members</TableHead>
                                    <TableHead className="text-right">Actions</TableHead>
                                </TableRow>
                            </TableHeader>
                            <TableBody>
                                {teams.map((team) => (
                                    <TableRow key={team.id}>
                                        <TableCell className="font-medium">
                                            <div className="flex items-center">
                                                <Users className="mr-2 h-4 w-4 text-muted-foreground" />
                                                {team.name}
                                            </div>
                                        </TableCell>
                                        <TableCell className="text-muted-foreground">
                                            {team.description || "-"}
                                        </TableCell>
                                        <TableCell>{team.memberCount || 0} members</TableCell>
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
                                                    <DropdownMenuItem onClick={() => handleEditTeamClick(team)}>
                                                        <Edit className="mr-2 h-4 w-4" />
                                                        Edit
                                                    </DropdownMenuItem>
                                                    <DropdownMenuSeparator />
                                                    <DropdownMenuItem
                                                        className="text-destructive"
                                                        onClick={() => handleDeleteTeam(team.id)}
                                                    >
                                                        <Trash2 className="mr-2 h-4 w-4" />
                                                        Delete
                                                    </DropdownMenuItem>
                                                </DropdownMenuContent>
                                            </DropdownMenu>
                                        </TableCell>
                                    </TableRow>
                                ))}
                                {teams.length === 0 && (
                                    <TableRow>
                                        <TableCell colSpan={4} className="h-24 text-center">
                                            <p className="text-muted-foreground">No teams yet.</p>
                                        </TableCell>
                                    </TableRow>
                                )}
                            </TableBody>
                        </Table>
                    </CardContent>
                </Card>
            </TabsContent>

            {/* Edit User Role Dialog */}
            <Dialog open={isEditUserOpen} onOpenChange={setIsEditUserOpen}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>Change Role</DialogTitle>
                        <DialogDescription>
                            Update the role for {selectedUser?.email}.
                        </DialogDescription>
                    </DialogHeader>
                    <div className="grid gap-4 py-4">
                        <div className="grid grid-cols-4 items-center gap-4">
                            <Label htmlFor="edit-role" className="text-right">Role</Label>
                            <Select value={editRole} onValueChange={setEditRole}>
                                <SelectTrigger className="col-span-3">
                                    <SelectValue placeholder="Select a role" />
                                </SelectTrigger>
                                <SelectContent>
                                    <SelectItem value="owner">Owner</SelectItem>
                                    <SelectItem value="admin">Admin</SelectItem>
                                    <SelectItem value="member">Member</SelectItem>
                                    <SelectItem value="viewer">Viewer</SelectItem>
                                </SelectContent>
                            </Select>
                        </div>
                    </div>
                    <DialogFooter>
                        <Button onClick={handleSaveRole}>Save Changes</Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>

            {/* Edit Team Dialog */}
            <Dialog open={isEditTeamOpen} onOpenChange={setIsEditTeamOpen}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>Edit Team</DialogTitle>
                        <DialogDescription>Update team details.</DialogDescription>
                    </DialogHeader>
                    <div className="grid gap-4 py-4">
                        <div className="grid gap-2">
                            <Label htmlFor="edit-team-name">Name</Label>
                            <Input
                                id="edit-team-name"
                                value={teamFormData.name}
                                onChange={(e) => setTeamFormData({ ...teamFormData, name: e.target.value })}
                            />
                        </div>
                        <div className="grid gap-2">
                            <Label htmlFor="edit-team-desc">Description</Label>
                            <Textarea
                                id="edit-team-desc"
                                value={teamFormData.description}
                                onChange={(e) => setTeamFormData({ ...teamFormData, description: e.target.value })}
                                placeholder="Optional description for this team"
                            />
                        </div>
                    </div>
                    <DialogFooter>
                        <Button onClick={handleUpdateTeam}>Save Changes</Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </Tabs>
    )
}
