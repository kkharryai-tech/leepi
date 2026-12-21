"use client"

import { useState } from 'react'
import { FileText, Loader2, Sparkles } from 'lucide-react'
import { useSummarizeDocument } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Badge } from '@/components/ui/badge'
import { toast } from 'sonner'

type SummaryType = 'brief' | 'detailed' | 'executive'

export function DocumentSummarizer() {
    const [selectedDocId, setSelectedDocId] = useState<string>('')
    const [summaryType, setSummaryType] = useState<SummaryType>('brief')
    const { data: documents = [], isLoading: isDocumentsLoading } = useDocumentsQuery()
    const summarizeMutation = useSummarizeDocument()
    const summarizationResult = summarizeMutation.data ?? null
    const isLoading = summarizeMutation.isPending
    const error = summarizeMutation.error

    const handleSummarize = async () => {
        if (!selectedDocId) return
        try {
            await summarizeMutation.mutateAsync({ documentId: selectedDocId, summaryType })
            toast.success('Document summarized successfully')
        } catch (error) {
            toast.error('Failed to summarize document')
        }
    }

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold tracking-tight">Document Summarizer</h2>
                <p className="text-muted-foreground">
                    Generate AI-powered summaries of your documents.
                </p>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Select Document</CardTitle>
                    <CardDescription>
                        Choose a document and summary type to generate.
                    </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="flex gap-4">
                        <Select value={selectedDocId} onValueChange={setSelectedDocId}>
                            <SelectTrigger className="w-[300px]">
                                <SelectValue placeholder="Select a document..." />
                            </SelectTrigger>
                            <SelectContent>
                                {documents.map((doc) => (
                                    <SelectItem key={doc.id} value={doc.id}>
                                        <div className="flex items-center gap-2">
                                            <FileText className="h-4 w-4" />
                                            <span className="truncate max-w-[200px]">{doc.title}</span>
                                        </div>
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                        {isDocumentsLoading && <Loader2 className="h-10 w-10 animate-spin text-muted-foreground" />}
                    </div>

                    <div className="flex gap-2">
                        <span className="text-sm font-medium self-center">Type:</span>
                        {(['brief', 'detailed', 'executive'] as const).map((type) => (
                            <Badge
                                key={type}
                                variant={summaryType === type ? 'default' : 'outline'}
                                className="cursor-pointer"
                                onClick={() => setSummaryType(type)}
                            >
                                {type.charAt(0).toUpperCase() + type.slice(1)}
                            </Badge>
                        ))}
                    </div>

                    <Button
                        onClick={handleSummarize}
                        disabled={!selectedDocId || isLoading}
                    >
                        {isLoading ? (
                            <>
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                Summarizing...
                            </>
                        ) : (
                            <>
                                <Sparkles className="mr-2 h-4 w-4" />
                                Generate Summary
                            </>
                        )}
                    </Button>
                </CardContent>
            </Card>

            {error && (
                <Card className="border-destructive">
                    <CardContent className="pt-6 text-destructive">
                        {error.message}
                    </CardContent>
                </Card>
            )}

            {summarizationResult && (
                <Card>
                    <CardHeader>
                        <div className="flex items-center justify-between">
                            <CardTitle>Summary</CardTitle>
                            <Badge variant="secondary">
                                {summarizationResult.word_count} words
                            </Badge>
                        </div>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <p className="text-muted-foreground leading-relaxed whitespace-pre-wrap">
                            {summarizationResult.summary}
                        </p>

                        {summarizationResult.key_points.length > 0 && (
                            <div className="pt-4 border-t">
                                <h4 className="text-sm font-medium mb-2">Key Points</h4>
                                <ul className="space-y-1">
                                    {summarizationResult.key_points.map((point, i) => (
                                        <li key={i} className="text-sm text-muted-foreground flex gap-2">
                                            <span className="text-primary">•</span>
                                            {point}
                                        </li>
                                    ))}
                                </ul>
                            </div>
                        )}
                    </CardContent>
                </Card>
            )}
        </div>
    )
}
