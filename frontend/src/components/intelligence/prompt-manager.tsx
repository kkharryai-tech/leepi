import { useState } from 'react'
import { usePromptsQuery, type PromptTemplate } from '@/hooks/queries/use-intelligence'
import { useCreatePrompt, useUpdatePrompt, useDeletePrompt } from '@/hooks/mutations/use-intelligence-mutations'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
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
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from "@/components/ui/table"
import { Plus, Trash2, Edit, MoreHorizontal } from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import {
    DropdownMenu,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"

export function PromptManager() {
    const { data: prompts = [], isLoading } = usePromptsQuery()
    const createMutation = useCreatePrompt()
    const updateMutation = useUpdatePrompt()
    const deleteMutation = useDeletePrompt()

    const [isCreateOpen, setIsCreateOpen] = useState(false)
    const [isEditOpen, setIsEditOpen] = useState(false)
    const [isDeleteOpen, setIsDeleteOpen] = useState(false)
    const [selectedPrompt, setSelectedPrompt] = useState<PromptTemplate | null>(null)
    const [formData, setFormData] = useState<Partial<PromptTemplate>>({
        name: '',
        systemPrompt: '',
        userPromptTemplate: 'Context: {context}\n\nQuestion: {query}',
        templateType: 'custom'
    })

    const handleCreate = async () => {
        try {
            await createMutation.mutateAsync(formData)
            setIsCreateOpen(false)
            setFormData({
                name: '',
                systemPrompt: '',
                userPromptTemplate: 'Context: {context}\n\nQuestion: {query}',
                templateType: 'custom'
            })
            toast.success('Prompt template created')
        } catch (error) {
            toast.error('Failed to create prompt template')
        }
    }

    const handleUpdate = async () => {
        if (!selectedPrompt) return
        try {
            await updateMutation.mutateAsync({ id: selectedPrompt.id, data: formData })
            setIsEditOpen(false)
            setSelectedPrompt(null)
            toast.success('Prompt template updated')
        } catch (error) {
            toast.error('Failed to update prompt template')
        }
    }

    const handleDelete = async () => {
        if (!selectedPrompt) return
        try {
            await deleteMutation.mutateAsync(selectedPrompt.id)
            setIsDeleteOpen(false)
            setSelectedPrompt(null)
            toast.success('Prompt template deleted')
        } catch (error) {
            toast.error('Failed to delete prompt template')
        }
    }

    const openEdit = (prompt: PromptTemplate) => {
        setSelectedPrompt(prompt)
        setFormData({
            name: prompt.name,
            systemPrompt: prompt.systemPrompt,
            userPromptTemplate: prompt.userPromptTemplate,
            templateType: prompt.templateType
        })
        setIsEditOpen(true)
    }

    const openDelete = (prompt: PromptTemplate) => {
        setSelectedPrompt(prompt)
        setIsDeleteOpen(true)
    }

    return (
        <div className="space-y-6">
            <div className="flex justify-between items-center">
                <div>
                    <h2 className="text-2xl font-bold tracking-tight">Prompt Templates</h2>
                    <p className="text-muted-foreground">Manage system prompts and user templates for RAG.</p>
                </div>
                <Button onClick={() => setIsCreateOpen(true)}>
                    <Plus className="mr-2 h-4 w-4" /> New Template
                </Button>
            </div>

            <Card>
                <CardContent className="p-0">
                    <Table>
                        <TableHeader>
                            <TableRow>
                                <TableHead>Name</TableHead>
                                <TableHead>Type</TableHead>
                                <TableHead>Created</TableHead>
                                <TableHead className="w-[100px]">Actions</TableHead>
                            </TableRow>
                        </TableHeader>
                        <TableBody>
                            {prompts.map((prompt) => (
                                <TableRow key={prompt.id}>
                                    <TableCell className="font-medium">
                                        <div className="flex items-center gap-2">
                                            {prompt.name}
                                            {prompt.isDefault && <Badge variant="secondary">Default</Badge>}
                                        </div>
                                    </TableCell>
                                    <TableCell className="capitalize">{prompt.templateType}</TableCell>
                                    <TableCell>{new Date(prompt.createdAt).toLocaleDateString()}</TableCell>
                                    <TableCell>
                                        <DropdownMenu>
                                            <DropdownMenuTrigger asChild>
                                                <Button variant="ghost" className="h-8 w-8 p-0">
                                                    <span className="sr-only">Open menu</span>
                                                    <MoreHorizontal className="h-4 w-4" />
                                                </Button>
                                            </DropdownMenuTrigger>
                                            <DropdownMenuContent align="end">
                                                <DropdownMenuItem onClick={() => openEdit(prompt)}>
                                                    <Edit className="mr-2 h-4 w-4" /> Edit
                                                </DropdownMenuItem>
                                                {!prompt.isDefault && (
                                                    <DropdownMenuItem
                                                        onClick={() => openDelete(prompt)}
                                                        className="text-destructive focus:text-destructive"
                                                        aria-label="Delete template"
                                                    >
                                                        <Trash2 className="mr-2 h-4 w-4" /> Delete
                                                    </DropdownMenuItem>
                                                )}
                                            </DropdownMenuContent>
                                        </DropdownMenu>
                                    </TableCell>
                                </TableRow>
                            ))}
                            {prompts.length === 0 && !isLoading && (
                                <TableRow>
                                    <TableCell colSpan={4} className="text-center py-8 text-muted-foreground">
                                        No templates found. Create one to get started.
                                    </TableCell>
                                </TableRow>
                            )}
                        </TableBody>
                    </Table>
                </CardContent>
            </Card>

            {/* Create Dialog */}
            <Dialog open={isCreateOpen} onOpenChange={setIsCreateOpen}>
                <DialogContent className="sm:max-w-[600px]">
                    <DialogHeader>
                        <DialogTitle>Create Prompt Template</DialogTitle>
                        <DialogDescription>
                            Define the system prompt and user message structure.
                        </DialogDescription>
                    </DialogHeader>
                    <div className="space-y-4 py-4">
                        <div className="space-y-2">
                            <Label htmlFor="name">Name</Label>
                            <Input
                                id="name"
                                value={formData.name}
                                onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                                placeholder="e.g., Creative Writer"
                            />
                        </div>
                        <div className="space-y-2">
                            <Label htmlFor="system_prompt">System Prompt</Label>
                            <Textarea
                                id="system_prompt"
                                value={formData.systemPrompt}
                                onChange={(e) => setFormData({ ...formData, systemPrompt: e.target.value })}
                                placeholder="You are a helpful assistant..."
                                className="h-24"
                            />
                        </div>
                        <div className="space-y-2">
                            <Label htmlFor="user_template">User Template</Label>
                            <Textarea
                                id="user_template"
                                value={formData.userPromptTemplate}
                                onChange={(e) => setFormData({ ...formData, userPromptTemplate: e.target.value })}
                                placeholder="Context: {context}..."
                                className="h-24 font-mono text-sm"
                            />
                            <p className="text-xs text-muted-foreground">
                                Must include {'{context}'} and {'{query}'} placeholders.
                            </p>
                        </div>
                    </div>
                    <DialogFooter>
                        <Button variant="outline" onClick={() => setIsCreateOpen(false)}>Cancel</Button>
                        <Button onClick={handleCreate}>Create Template</Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>

            {/* Edit Dialog */}
            <Dialog open={isEditOpen} onOpenChange={setIsEditOpen}>
                <DialogContent className="sm:max-w-[600px]">
                    <DialogHeader>
                        <DialogTitle>Edit Prompt Template</DialogTitle>
                    </DialogHeader>
                    <div className="space-y-4 py-4">
                        <div className="space-y-2">
                            <Label htmlFor="edit-name">Name</Label>
                            <Input
                                id="edit-name"
                                value={formData.name}
                                onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                            />
                        </div>
                        <div className="space-y-2">
                            <Label htmlFor="edit-system">System Prompt</Label>
                            <Textarea
                                id="edit-system"
                                value={formData.systemPrompt}
                                onChange={(e) => setFormData({ ...formData, systemPrompt: e.target.value })}
                                className="h-24"
                            />
                        </div>
                        <div className="space-y-2">
                            <Label htmlFor="edit-user">User Template</Label>
                            <Textarea
                                id="edit-user"
                                value={formData.userPromptTemplate}
                                onChange={(e) => setFormData({ ...formData, userPromptTemplate: e.target.value })}
                                className="h-24 font-mono text-sm"
                            />
                        </div>
                    </div>
                    <DialogFooter>
                        <Button variant="outline" onClick={() => setIsEditOpen(false)}>Cancel</Button>
                        <Button onClick={handleUpdate}>Save Changes</Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>

            {/* Delete Dialog */}
            <Dialog open={isDeleteOpen} onOpenChange={setIsDeleteOpen}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>Delete Template</DialogTitle>
                        <DialogDescription>
                            Are you sure you want to delete "{selectedPrompt?.name}"? This action cannot be undone.
                        </DialogDescription>
                    </DialogHeader>
                    <DialogFooter>
                        <Button variant="outline" onClick={() => setIsDeleteOpen(false)}>Cancel</Button>
                        <Button variant="destructive" onClick={handleDelete}>Delete</Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    )
}
