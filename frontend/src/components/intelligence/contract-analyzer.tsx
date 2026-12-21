"use client"

import { useState } from 'react'
import { Scale, Loader2, AlertTriangle, CheckCircle, Users, ShieldCheck, ShieldAlert, Library } from 'lucide-react'
import { type ContractAnalysisResult, type ClauseDeviation } from '@/hooks/queries/use-intelligence'
import { useAnalyzeContract } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { toast } from 'sonner'

// Compliance Score Bar Component
function ComplianceScoreBar({ score }: { score: number }) {
    const percentage = Math.round(score * 100)
    const getColor = () => {
        if (percentage >= 80) return 'bg-green-500'
        if (percentage >= 60) return 'bg-yellow-500'
        return 'bg-red-500'
    }
    const getLabel = () => {
        if (percentage >= 80) return 'Excellent'
        if (percentage >= 60) return 'Fair'
        return 'Needs Review'
    }

    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2 text-lg">
                    <ShieldCheck className="w-5 h-5 text-primary" />
                    Compliance Score
                </CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
                <div className="flex items-center justify-between">
                    <span className="text-3xl font-bold">{percentage}%</span>
                    <Badge variant={percentage >= 80 ? 'default' : percentage >= 60 ? 'secondary' : 'destructive'}>
                        {getLabel()}
                    </Badge>
                </div>
                <div className="w-full h-3 bg-muted rounded-full overflow-hidden">
                    <div
                        className={`h-full ${getColor()} transition-all duration-500`}
                        style={{ width: `${percentage}%` }}
                    />
                </div>
                <p className="text-xs text-muted-foreground">
                    Based on comparison against your clause library standards
                </p>
            </CardContent>
        </Card>
    )
}

// Deviation Alerts Component
function DeviationAlerts({ deviations }: { deviations: ClauseDeviation[] }) {
    const getSeverityVariant = (severity: string) => {
        switch (severity) {
            case 'high': return 'destructive'
            case 'medium': return 'secondary'
            case 'low': return 'outline'
            default: return 'secondary'
        }
    }

    const getSeverityIcon = (severity: string) => {
        switch (severity) {
            case 'high': return '🔴'
            case 'medium': return '🟡'
            case 'low': return '🟢'
            default: return '⚪'
        }
    }

    return (
        <Card className="border-yellow-500/30">
            <CardHeader>
                <CardTitle className="flex items-center gap-2">
                    <ShieldAlert className="w-5 h-5 text-yellow-500" />
                    Clause Deviations ({deviations.length})
                </CardTitle>
                <CardDescription>
                    Terms that differ from your clause library standards
                </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
                {deviations.map((deviation, i) => (
                    <div key={i} className="p-3 border rounded-lg space-y-2 bg-muted/50">
                        <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                                <span>{getSeverityIcon(deviation.severity)}</span>
                                <Badge variant={getSeverityVariant(deviation.severity) as any}>
                                    {deviation.severity}
                                </Badge>
                                <span className="text-sm font-medium capitalize">
                                    {deviation.clause_category.replace(/_/g, ' ')}
                                </span>
                            </div>
                            <Badge variant="outline" className="font-mono text-xs">
                                {Math.round(deviation.similarity * 100)}% match
                            </Badge>
                        </div>
                        <div className="grid grid-cols-2 gap-3 text-sm">
                            <div>
                                <p className="text-xs text-muted-foreground mb-1">Expected (Standard):</p>
                                <p className="text-xs bg-green-500/10 p-2 rounded border-l-2 border-green-500 line-clamp-3">
                                    {deviation.expected}
                                </p>
                            </div>
                            <div>
                                <p className="text-xs text-muted-foreground mb-1">Found (Contract):</p>
                                <p className="text-xs bg-yellow-500/10 p-2 rounded border-l-2 border-yellow-500 line-clamp-3">
                                    {deviation.found}
                                </p>
                            </div>
                        </div>
                        {deviation.guidance && (
                            <p className="text-xs text-primary">💡 {deviation.guidance}</p>
                        )}
                    </div>
                ))}
            </CardContent>
        </Card>
    )
}

export function ContractAnalyzer() {
    const [selectedDocId, setSelectedDocId] = useState<string>('')
    const { data: documents = [], isLoading: isDocumentsLoading } = useDocumentsQuery()
    const analyzeMutation = useAnalyzeContract()
    const contractAnalysisResult = analyzeMutation.data ?? null
    const isLoading = analyzeMutation.isPending
    const error = analyzeMutation.error

    const handleAnalyze = async () => {
        if (!selectedDocId) return
        try {
            await analyzeMutation.mutateAsync({ documentId: selectedDocId })
            toast.success('Contract analyzed successfully')
        } catch (error) {
            toast.error('Failed to analyze contract')
        }
    }

    const getSeverityVariant = (severity: string) => {
        switch (severity) {
            case 'high': return 'destructive'
            case 'medium': return 'secondary'
            case 'low': return 'outline'
            default: return 'secondary'
        }
    }

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold tracking-tight">Contract Analyzer</h2>
                <p className="text-muted-foreground">
                    Extract obligations, terms, and risks from contracts.
                </p>
            </div>

            <Card>
                <CardHeader>
                    <CardTitle>Select Contract</CardTitle>
                    <CardDescription>
                        Choose a contract document to analyze.
                    </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="flex gap-4">
                        <Select value={selectedDocId} onValueChange={setSelectedDocId}>
                            <SelectTrigger className="w-[300px]">
                                <SelectValue placeholder="Select a contract..." />
                            </SelectTrigger>
                            <SelectContent>
                                {documents.map((doc) => (
                                    <SelectItem key={doc.id} value={doc.id}>
                                        <div className="flex items-center gap-2">
                                            <Scale className="h-4 w-4" />
                                            <span className="truncate max-w-[200px]">{doc.title}</span>
                                        </div>
                                    </SelectItem>
                                ))}
                            </SelectContent>
                        </Select>
                        {isDocumentsLoading && <Loader2 className="h-10 w-10 animate-spin text-muted-foreground" />}
                    </div>

                    <Button
                        onClick={handleAnalyze}
                        disabled={!selectedDocId || isLoading}
                    >
                        {isLoading ? (
                            <>
                                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                Analyzing...
                            </>
                        ) : (
                            <>
                                <Scale className="mr-2 h-4 w-4" />
                                Analyze Contract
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

            {contractAnalysisResult && (
                <>
                    {/* Compliance Score - NEW */}
                    {contractAnalysisResult.compliance_score !== null &&
                        contractAnalysisResult.compliance_score !== undefined && (
                            <ComplianceScoreBar score={contractAnalysisResult.compliance_score} />
                        )}

                    {/* Deviation Alerts - NEW */}
                    {contractAnalysisResult.deviations &&
                        contractAnalysisResult.deviations.length > 0 && (
                            <DeviationAlerts deviations={contractAnalysisResult.deviations} />
                        )}

                    {/* Contract Overview */}
                    <Card>
                        <CardHeader>
                            <div className="flex items-center justify-between">
                                <CardTitle>{contractAnalysisResult.contract_type}</CardTitle>
                                <div className="flex gap-2">
                                    {contractAnalysisResult.effective_date && (
                                        <Badge variant="outline">
                                            From: {contractAnalysisResult.effective_date}
                                        </Badge>
                                    )}
                                    {contractAnalysisResult.expiration_date && (
                                        <Badge variant="outline">
                                            To: {contractAnalysisResult.expiration_date}
                                        </Badge>
                                    )}
                                </div>
                            </div>
                        </CardHeader>
                        <CardContent className="space-y-4">
                            {contractAnalysisResult.parties.length > 0 && (
                                <div className="flex items-center gap-2">
                                    <Users className="w-4 h-4 text-muted-foreground" />
                                    <span className="text-sm text-muted-foreground">
                                        Parties: {contractAnalysisResult.parties.join(', ')}
                                    </span>
                                </div>
                            )}
                            <p className="text-muted-foreground text-sm">{contractAnalysisResult.summary}</p>
                        </CardContent>
                    </Card>

                    {/* Risks */}
                    {contractAnalysisResult.risks.length > 0 && (
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center gap-2">
                                    <AlertTriangle className="w-5 h-5 text-yellow-500" />
                                    Identified Risks
                                </CardTitle>
                            </CardHeader>
                            <CardContent className="space-y-3">
                                {contractAnalysisResult.risks.map((risk, i) => (
                                    <div key={i} className="p-3 border rounded-lg space-y-1">
                                        <div className="flex items-center gap-2">
                                            <Badge variant={getSeverityVariant(risk.severity) as any}>
                                                {risk.severity}
                                            </Badge>
                                            <span className="text-sm font-medium">{risk.risk_type}</span>
                                        </div>
                                        <p className="text-sm text-muted-foreground">{risk.description}</p>
                                        {risk.recommendation && (
                                            <p className="text-xs text-primary">💡 {risk.recommendation}</p>
                                        )}
                                    </div>
                                ))}
                            </CardContent>
                        </Card>
                    )}

                    {/* Key Terms */}
                    {contractAnalysisResult.key_terms && contractAnalysisResult.key_terms.length > 0 && (
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center gap-2">
                                    <Scale className="w-5 h-5 text-primary" />
                                    Key Terms
                                </CardTitle>
                            </CardHeader>
                            <CardContent>
                                <div className="overflow-x-auto">
                                    <table className="w-full text-sm">
                                        <thead>
                                            <tr className="border-b">
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Term</th>
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Description</th>
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Value</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {contractAnalysisResult.key_terms.map((term, i) => (
                                                <tr key={i} className="border-b last:border-0 hover:bg-muted/50">
                                                    <td className="py-2 px-3 font-medium capitalize">
                                                        {term.term_type.replace(/_/g, ' ')}
                                                    </td>
                                                    <td className="py-2 px-3 text-muted-foreground">
                                                        {term.description}
                                                    </td>
                                                    <td className="py-2 px-3">
                                                        <Badge variant="secondary" className="font-mono">
                                                            {term.value}
                                                        </Badge>
                                                    </td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            </CardContent>
                        </Card>
                    )}

                    {/* Obligations */}
                    {contractAnalysisResult.obligations.length > 0 && (
                        <Card>
                            <CardHeader>
                                <CardTitle className="flex items-center gap-2">
                                    <CheckCircle className="w-5 h-5 text-green-500" />
                                    Obligations
                                </CardTitle>
                            </CardHeader>
                            <CardContent>
                                <div className="overflow-x-auto">
                                    <table className="w-full text-sm">
                                        <thead>
                                            <tr className="border-b">
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Party</th>
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Obligation</th>
                                                <th className="text-left py-2 px-3 font-medium text-muted-foreground">Priority</th>
                                            </tr>
                                        </thead>
                                        <tbody>
                                            {contractAnalysisResult.obligations.map((ob, i) => (
                                                <tr key={i} className="border-b last:border-0 hover:bg-muted/50">
                                                    <td className="py-2 px-3">
                                                        <Badge variant="outline">{ob.party}</Badge>
                                                    </td>
                                                    <td className="py-2 px-3 text-muted-foreground">
                                                        {ob.obligation}
                                                    </td>
                                                    <td className="py-2 px-3">
                                                        {ob.priority && (
                                                            <Badge variant={
                                                                ob.priority === 'high' ? 'destructive' :
                                                                    ob.priority === 'medium' ? 'secondary' : 'outline'
                                                            }>
                                                                {ob.priority === 'high' && '🔴 '}
                                                                {ob.priority === 'medium' && '🟡 '}
                                                                {ob.priority === 'low' && '🟢 '}
                                                                {ob.priority}
                                                            </Badge>
                                                        )}
                                                    </td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            </CardContent>
                        </Card>
                    )}
                </>
            )}
        </div>
    )
}
