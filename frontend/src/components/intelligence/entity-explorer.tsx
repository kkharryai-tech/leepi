import { useState } from 'react'
import { useEntitySearchQuery } from '@/hooks/queries/use-intelligence'
import { useExtractEntities } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from "@/components/ui/table"
import { Badge } from '@/components/ui/badge'
import { Search, RefreshCw, FileText, Loader2 } from 'lucide-react'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { toast } from 'sonner'

export function EntityExplorer() {
    const { data: documents = [] } = useDocumentsQuery()
    const [search, setSearch] = useState('')
    const [submittedSearch, setSubmittedSearch] = useState('')
    const [selectedDocId, setSelectedDocId] = useState<string>('')

    const { data: entities = [], isLoading } = useEntitySearchQuery(submittedSearch || undefined)
    const extractMutation = useExtractEntities()
    const isExtracting = extractMutation.isPending

    const handleSearch = (e: React.FormEvent) => {
        e.preventDefault()
        setSubmittedSearch(search)
    }

    const handleExtract = async () => {
        if (!selectedDocId) return
        try {
            await extractMutation.mutateAsync(selectedDocId)
            toast.success('Entities extracted successfully')
            setSelectedDocId('') // Reset selection
        } catch (error) {
            toast.error('Failed to extract entities')
        }
    }

    return (
        <div className="space-y-6">
            <div className="flex justify-between items-center">
                <div>
                    <h2 className="text-2xl font-bold tracking-tight">Entity Explorer</h2>
                    <p className="text-muted-foreground">View and search extracted entities from your documents.</p>
                </div>
                <div className="flex gap-2">
                    <div className="flex gap-2">
                        <Select value={selectedDocId} onValueChange={setSelectedDocId}>
                            <SelectTrigger className="w-[250px]">
                                <SelectValue placeholder="Select document to extract..." />
                            </SelectTrigger>
                            <SelectContent>
                                {documents.map((doc) => (
                                    <SelectItem key={doc.id} value={doc.id}>
                                        <div className="flex items-center gap-2">
                                            <FileText className="h-4 w-4" />
                                            <span className="truncate max-w-[180px]">{doc.title}</span>
                                        </div>
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                        <Button
                            onClick={handleExtract}
                            disabled={!selectedDocId || isExtracting}
                        >
                            {isExtracting ? (
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                            ) : (
                                <RefreshCw className="mr-2 h-4 w-4" />
                            )}
                            Extract
                        </Button>
                    </div>
                </div>
            </div>

            <Card>
                <CardHeader>
                    <div className="flex items-center gap-4">
                        <form onSubmit={handleSearch} className="flex-1 flex items-center gap-2">
                            <div className="relative flex-1">
                                <Search className="absolute left-2 top-2.5 h-4 w-4 text-muted-foreground" />
                                <Input
                                    placeholder="Search entities..."
                                    className="pl-8"
                                    value={search}
                                    onChange={(e) => setSearch(e.target.value)}
                                />
                            </div>
                            <Button type="submit">Search</Button>
                        </form>
                    </div>
                </CardHeader>
                <CardContent className="p-0">
                    <Table>
                        <TableHeader>
                            <TableRow>
                                <TableHead>Value</TableHead>
                                <TableHead>Type</TableHead>
                                <TableHead>Confidence</TableHead>
                                <TableHead>Context</TableHead>
                            </TableRow>
                        </TableHeader>
                        <TableBody>
                            {entities.map((entity) => (
                                <TableRow key={entity.id}>
                                    <TableCell className="font-medium">{entity.value}</TableCell>
                                    <TableCell>
                                        <Badge variant="outline" className="capitalize">
                                            {entity.entityType}
                                        </Badge>
                                    </TableCell>
                                    <TableCell>
                                        <span className={
                                            entity.confidence > 0.8 ? "text-green-600 font-medium" :
                                                entity.confidence > 0.5 ? "text-yellow-600" : "text-red-600"
                                        }>
                                            {(entity.confidence * 100).toFixed(0)}%
                                        </span>
                                    </TableCell>
                                    <TableCell className="max-w-md truncate text-muted-foreground" title={entity.context || ''}>
                                        {entity.context || '-'}
                                    </TableCell>
                                </TableRow>
                            ))}
                            {entities.length === 0 && !isLoading && (
                                <TableRow>
                                    <TableCell colSpan={4} className="text-center py-8 text-muted-foreground">
                                        No entities found.
                                    </TableCell>
                                </TableRow>
                            )}
                        </TableBody>
                    </Table>
                </CardContent>
            </Card>
        </div>
    )
}
