import { useState } from 'react'
import { useClassificationQuery, useFormFieldsQuery } from '@/hooks/queries/use-intelligence'
import { useClassifyDocument, useExtractFormFields } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Badge } from '@/components/ui/badge'
import { Loader2, FileText, CheckCircle, AlertCircle } from 'lucide-react'
import { toast } from 'sonner'

export function DocumentIntelligence() {
    const { data: documents = [], isLoading: isDocumentsLoading } = useDocumentsQuery()
    const [selectedDocId, setSelectedDocId] = useState<string>('')

    // TanStack Query auto-fetches when selectedDocId changes
    const { data: classificationResult } = useClassificationQuery(selectedDocId || undefined)
    const { data: formExtractionResult } = useFormFieldsQuery(selectedDocId || undefined)

    const classifyMutation = useClassifyDocument()
    const extractFormsMutation = useExtractFormFields()
    const isIntelligenceLoading = classifyMutation.isPending || extractFormsMutation.isPending

    const handleClassify = async () => {
        if (!selectedDocId) return
        try {
            await classifyMutation.mutateAsync({ documentId: selectedDocId })
            toast.success('Document classified successfully')
        } catch (error) {
            toast.error('Failed to classify document')
        }
    }

    const handleExtractForms = async () => {
        if (!selectedDocId) return
        try {
            await extractFormsMutation.mutateAsync({ documentId: selectedDocId })
            toast.success('Form fields extracted successfully')
        } catch (error) {
            toast.error('Failed to extract form fields')
        }
    }

    const selectedDoc = documents.find(d => d.id === selectedDocId)

    return (
        <div className="space-y-6">
            <div className="flex justify-between items-center">
                <div>
                    <h2 className="text-2xl font-bold tracking-tight">Document Intelligence</h2>
                    <p className="text-muted-foreground">
                        Classify documents and extract structured form data.
                    </p>
                </div>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Select Document</CardTitle>
                    <CardDescription>
                        Choose a document to analyze.
                    </CardDescription>
                </CardHeader>
                <CardContent>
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
                </CardContent>
            </Card>

            {selectedDocId && (
                <Tabs defaultValue="classification" className="space-y-4">
                    <TabsList>
                        <TabsTrigger value="classification">Classification</TabsTrigger>
                        <TabsTrigger value="forms">Form Extraction</TabsTrigger>
                    </TabsList>

                    <TabsContent value="classification" className="space-y-4">
                        <Card>
                            <CardHeader>
                                <CardTitle>Document Classification</CardTitle>
                                <CardDescription>
                                    Automatically categorize this document based on its content.
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-6">
                                <Button
                                    onClick={handleClassify}
                                    disabled={isIntelligenceLoading}
                                >
                                    {isIntelligenceLoading ? (
                                        <>
                                            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                            Classifying...
                                        </>
                                    ) : (
                                        'Classify Document'
                                    )}
                                </Button>

                                {classificationResult && classificationResult.documentId === selectedDocId && (
                                    <div className="space-y-4 border rounded-lg p-4 bg-slate-50 dark:bg-slate-900">
                                        <div className="flex items-center justify-between">
                                            <div>
                                                <h4 className="font-semibold text-lg">
                                                    {classificationResult.primaryCategory}
                                                </h4>
                                                <p className="text-sm text-muted-foreground">
                                                    Confidence: {(classificationResult.confidence * 100).toFixed(1)}%
                                                </p>
                                            </div>
                                            <Badge variant={classificationResult.confidence > 0.8 ? 'default' : 'secondary'}>
                                                {classificationResult.classifierUsed}
                                            </Badge>
                                        </div>

                                        {classificationResult.reasoning && (
                                            <div className="text-sm text-muted-foreground">
                                                <span className="font-medium text-foreground">Reasoning: </span>
                                                {classificationResult.reasoning}
                                            </div>
                                        )}

                                        {classificationResult.allCategories.length > 0 && (
                                            <div className="space-y-2">
                                                <h5 className="text-sm font-medium">Alternative Categories</h5>
                                                <div className="flex flex-wrap gap-2">
                                                    {classificationResult.allCategories.map((cat, idx) => (
                                                        <Badge key={idx} variant="outline">
                                                            {cat.category} ({(cat.confidence * 100).toFixed(0)}%)
                                                        </Badge>
                                                    ))}
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                )}
                            </CardContent>
                        </Card>
                    </TabsContent>

                    <TabsContent value="forms" className="space-y-4">
                        <Card>
                            <CardHeader>
                                <CardTitle>Form Field Extraction</CardTitle>
                                <CardDescription>
                                    Extract structured key-value pairs from forms and invoices.
                                </CardDescription>
                            </CardHeader>
                            <CardContent className="space-y-6">
                                <Button
                                    onClick={handleExtractForms}
                                    disabled={isIntelligenceLoading}
                                >
                                    {isIntelligenceLoading ? (
                                        <>
                                            <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                            Extracting...
                                        </>
                                    ) : (
                                        'Extract Fields'
                                    )}
                                </Button>

                                {formExtractionResult && formExtractionResult.documentId === selectedDocId && (
                                    <div className="space-y-4">
                                        <div className="flex items-center justify-between">
                                            <h4 className="font-medium">Extracted Fields</h4>
                                            <span className="text-xs text-muted-foreground">
                                                {formExtractionResult.extractionTimeMs}ms
                                            </span>
                                        </div>

                                        <div className="grid gap-4 md:grid-cols-2">
                                            {formExtractionResult.fields.map((field) => (
                                                <div key={field.id} className="p-3 border rounded-lg space-y-1 bg-card">
                                                    <div className="flex justify-between items-start">
                                                        <span className="text-sm font-medium text-muted-foreground">
                                                            {field.fieldName}
                                                        </span>
                                                        {field.isVerified && (
                                                            <CheckCircle className="h-3 w-3 text-green-500" />
                                                        )}
                                                    </div>
                                                    <div className="font-medium break-words">
                                                        {field.fieldValue}
                                                    </div>
                                                    <div className="flex items-center gap-2 mt-2">
                                                        <Badge variant="secondary" className="text-[10px] h-5">
                                                            {field.fieldType}
                                                        </Badge>
                                                        <span className={`text-[10px] ${field.confidence > 0.8 ? 'text-green-600' : 'text-yellow-600'
                                                            }`}>
                                                            {(field.confidence * 100).toFixed(0)}% conf
                                                        </span>
                                                    </div>
                                                </div>
                                            ))}
                                        </div>

                                        {formExtractionResult.fields.length === 0 && (
                                            <div className="text-center py-8 text-muted-foreground">
                                                No fields extracted.
                                            </div>
                                        )}
                                    </div>
                                )}
                            </CardContent>
                        </Card>
                    </TabsContent>
                </Tabs>
            )}
        </div>
    )
}
