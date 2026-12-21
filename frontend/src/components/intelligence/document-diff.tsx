"use client"

import { useState, useMemo } from 'react'
import { GitCompare, Loader2, Plus, Minus, RefreshCw, FileText, ArrowRight } from 'lucide-react'
import { type DocumentDiffResult } from '@/hooks/queries/use-intelligence'
import { useCompareDocuments } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Badge } from '@/components/ui/badge'
import { toast } from 'sonner'

type DiffEngine = 'text' | 'semantic' | 'structured'

// Parse unified diff format into structured lines
interface DiffLine {
    type: 'add' | 'remove' | 'context' | 'header'
    content: string
    lineNumber?: number
}

function parseDiffContent(diffContent: string): DiffLine[] {
    if (!diffContent) return []

    const lines = diffContent.split('\n')
    const result: DiffLine[] = []
    let lineNum = 0

    for (const line of lines) {
        if (line.startsWith('@@')) {
            // Hunk header
            result.push({ type: 'header', content: line })
            // Extract starting line number
            const match = line.match(/@@ -(\d+)/)
            if (match) lineNum = parseInt(match[1])
        } else if (line.startsWith('+')) {
            result.push({ type: 'add', content: line.slice(1), lineNumber: lineNum++ })
        } else if (line.startsWith('-')) {
            result.push({ type: 'remove', content: line.slice(1), lineNumber: lineNum })
        } else if (line.startsWith(' ') || line === '') {
            result.push({ type: 'context', content: line.slice(1) || '', lineNumber: lineNum++ })
        }
    }

    return result
}

export function DocumentDiff() {
    const [doc1Id, setDoc1Id] = useState<string>('')
    const [doc2Id, setDoc2Id] = useState<string>('')
    const [engine, setEngine] = useState<DiffEngine>('text')
    const { data: documents = [], isLoading: isDocumentsLoading } = useDocumentsQuery()
    const compareMutation = useCompareDocuments()
    const documentDiffResult = compareMutation.data ?? null
    const isLoading = compareMutation.isPending
    const error = compareMutation.error

    const handleCompare = async () => {
        if (!doc1Id || !doc2Id) return
        try {
            await compareMutation.mutateAsync({ doc1Id, doc2Id, engine })
            toast.success('Documents compared successfully')
        } catch (error) {
            toast.error('Failed to compare documents')
        }
    }

    // Parse diff content for visual display
    const parsedDiff = useMemo(() => {
        if (!documentDiffResult?.diffContent) return []
        return parseDiffContent(documentDiffResult.diffContent)
    }, [documentDiffResult?.diffContent])

    // Get doc names for display
    const doc1Name = documents.find(d => d.id === doc1Id)?.title || 'Document 1'
    const doc2Name = documents.find(d => d.id === doc2Id)?.title || 'Document 2'

    // Safe similarity score
    const similarityScore = documentDiffResult?.similarityScore
    const displaySimilarity = typeof similarityScore === 'number' && !isNaN(similarityScore)
        ? (similarityScore * 100).toFixed(1)
        : '—'

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold tracking-tight">Document Diff</h2>
                <p className="text-muted-foreground">
                    Compare two documents and view differences.
                </p>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Select Documents</CardTitle>
                    <CardDescription>
                        Choose two documents to compare.
                    </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="grid gap-4 md:grid-cols-2">
                        <div className="space-y-2">
                            <label className="text-sm font-medium">Original Document</label>
                            <Select value={doc1Id} onValueChange={setDoc1Id}>
                                <SelectTrigger>
                                    <SelectValue placeholder="Select document..." />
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
                        </div>

                        <div className="space-y-2">
                            <label className="text-sm font-medium">Modified Document</label>
                            <Select value={doc2Id} onValueChange={setDoc2Id}>
                                <SelectTrigger>
                                    <SelectValue placeholder="Select document..." />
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
                        </div>
                    </div>

                    <div className="flex gap-2 items-center">
                        <span className="text-sm font-medium">Engine:</span>
                        {(['text', 'semantic', 'structured'] as const).map((eng) => (
                            <Badge
                                key={eng}
                                variant={engine === eng ? 'default' : 'outline'}
                                className="cursor-pointer"
                                onClick={() => setEngine(eng)}
                            >
                                {eng.charAt(0).toUpperCase() + eng.slice(1)}
                            </Badge>
                        ))}
                    </div>

                    <Button
                        onClick={handleCompare}
                        disabled={!doc1Id || !doc2Id || isLoading}
                    >
                        {isLoading ? (
                            <>
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                Comparing...
                            </>
                        ) : (
                            <>
                                <GitCompare className="mr-2 h-4 w-4" />
                                Compare Documents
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

            {documentDiffResult && (
                <>
                    {/* Summary Header */}
                    <Card className="bg-gradient-to-r from-muted/50 to-muted">
                        <CardContent className="py-4">
                            <div className="flex items-center justify-center gap-4 text-sm">
                                <div className="flex items-center gap-2">
                                    <FileText className="h-4 w-4 text-muted-foreground" />
                                    <span className="font-medium truncate max-w-[200px]">{doc1Name}</span>
                                </div>
                                <ArrowRight className="h-5 w-5 text-muted-foreground" />
                                <div className="flex items-center gap-2">
                                    <FileText className="h-4 w-4 text-muted-foreground" />
                                    <span className="font-medium truncate max-w-[200px]">{doc2Name}</span>
                                </div>
                            </div>
                        </CardContent>
                    </Card>

                    {/* Stats Grid */}
                    <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                        <Card>
                            <CardContent className="pt-6 text-center">
                                <div className="text-2xl font-bold">{documentDiffResult.totalChanges || 0}</div>
                                <div className="text-xs text-muted-foreground">Total Changes</div>
                            </CardContent>
                        </Card>
                        <Card className="border-green-500/30 bg-green-500/5">
                            <CardContent className="pt-6 text-center">
                                <div className="text-2xl font-bold text-green-500 flex items-center justify-center gap-1">
                                    <Plus className="w-4 h-4" />
                                    {documentDiffResult.additions || 0}
                                </div>
                                <div className="text-xs text-muted-foreground">Added</div>
                            </CardContent>
                        </Card>
                        <Card className="border-red-500/30 bg-red-500/5">
                            <CardContent className="pt-6 text-center">
                                <div className="text-2xl font-bold text-red-500 flex items-center justify-center gap-1">
                                    <Minus className="w-4 h-4" />
                                    {documentDiffResult.deletions || 0}
                                </div>
                                <div className="text-xs text-muted-foreground">Removed</div>
                            </CardContent>
                        </Card>
                        <Card className="border-yellow-500/30 bg-yellow-500/5">
                            <CardContent className="pt-6 text-center">
                                <div className="text-2xl font-bold text-yellow-500 flex items-center justify-center gap-1">
                                    <RefreshCw className="w-4 h-4" />
                                    {documentDiffResult.modifications || 0}
                                </div>
                                <div className="text-xs text-muted-foreground">Modified</div>
                            </CardContent>
                        </Card>
                        <Card className="border-primary/30 bg-primary/5">
                            <CardContent className="pt-6 text-center">
                                <div className="text-2xl font-bold text-primary">
                                    {displaySimilarity}%
                                </div>
                                <div className="text-xs text-muted-foreground">Similar</div>
                            </CardContent>
                        </Card>
                    </div>

                    {/* Similarity Progress Bar */}
                    {typeof similarityScore === 'number' && !isNaN(similarityScore) && (
                        <Card>
                            <CardContent className="pt-6">
                                <div className="flex items-center justify-between mb-2">
                                    <span className="text-sm font-medium">Similarity Score</span>
                                    <span className="text-lg font-bold">{displaySimilarity}%</span>
                                </div>
                                <div className="h-3 bg-secondary rounded-full overflow-hidden">
                                    <div
                                        className="h-full transition-all rounded-full"
                                        style={{
                                            width: `${similarityScore * 100}%`,
                                            background: similarityScore > 0.8
                                                ? 'linear-gradient(90deg, #22c55e, #4ade80)'
                                                : similarityScore > 0.5
                                                    ? 'linear-gradient(90deg, #eab308, #facc15)'
                                                    : 'linear-gradient(90deg, #ef4444, #f87171)'
                                        }}
                                    />
                                </div>
                            </CardContent>
                        </Card>
                    )}

                    {/* Visual Diff Display */}
                    {parsedDiff.length > 0 && (
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center gap-2">
                                    <GitCompare className="w-5 h-5" />
                                    Diff View
                                </CardTitle>
                                <CardDescription>
                                    <span className="inline-flex items-center gap-2">
                                        <span className="inline-block w-3 h-3 rounded bg-green-500/20 border border-green-500"></span> Added
                                        <span className="inline-block w-3 h-3 rounded bg-red-500/20 border border-red-500 ml-2"></span> Removed
                                    </span>
                                </CardDescription>
                            </CardHeader>
                            <CardContent>
                                <div className="rounded-lg border overflow-hidden max-h-[500px] overflow-y-auto">
                                    <div className="font-mono text-sm">
                                        {parsedDiff.map((line, i) => (
                                            <div
                                                key={i}
                                                className={`
                                                    flex border-b border-border/50 last:border-0
                                                    ${line.type === 'add' ? 'bg-green-500/10 text-green-400' : ''}
                                                    ${line.type === 'remove' ? 'bg-red-500/10 text-red-400' : ''}
                                                    ${line.type === 'header' ? 'bg-primary/10 text-primary font-semibold' : ''}
                                                    ${line.type === 'context' ? 'text-muted-foreground' : ''}
                                                `}
                                            >
                                                {/* Line indicator */}
                                                <div className="w-8 flex-shrink-0 text-center py-1 border-r border-border/50 text-xs">
                                                    {line.type === 'add' && <Plus className="w-3 h-3 mx-auto text-green-500" />}
                                                    {line.type === 'remove' && <Minus className="w-3 h-3 mx-auto text-red-500" />}
                                                    {line.type === 'context' && <span className="text-muted-foreground/50">&nbsp;</span>}
                                                    {line.type === 'header' && <span className="text-primary">@@</span>}
                                                </div>
                                                {/* Content */}
                                                <div className="flex-1 py-1 px-3 whitespace-pre-wrap break-all">
                                                    {line.content || '\u00A0'}
                                                </div>
                                            </div>
                                        ))}
                                    </div>
                                </div>
                            </CardContent>
                        </Card>
                    )}

                    {/* Raw diff fallback if parsing fails */}
                    {parsedDiff.length === 0 && documentDiffResult.diffContent && (
                        <Card>
                            <CardHeader>
                                <CardTitle>Diff Output</CardTitle>
                            </CardHeader>
                            <CardContent>
                                <pre className="text-xs text-muted-foreground overflow-x-auto whitespace-pre-wrap font-mono bg-muted p-4 rounded-lg max-h-96 overflow-y-auto">
                                    {documentDiffResult.diffContent}
                                </pre>
                            </CardContent>
                        </Card>
                    )}
                </>
            )}
        </div>
    )
}
