import {
    Table,
    TableBody,
    TableCell,
    TableHead,
    TableHeader,
    TableRow,
} from "@/components/ui/table"
import { Badge } from "@/components/ui/badge"
import { EvaluationRun } from "@/hooks/queries/use-evaluation"
import { format } from "date-fns"
import { GitCommit } from "lucide-react"

interface EvaluationRunsTableProps {
    runs: EvaluationRun[]
}

export function EvaluationRunsTable({ runs }: EvaluationRunsTableProps) {
    const formatScore = (score: number | null) => {
        if (score === null) return "-"
        return (score * 100).toFixed(1) + "%"
    }

    return (
        <div className="rounded-md border">
            <Table>
                <TableHeader>
                    <TableRow>
                        <TableHead>Name</TableHead>
                        <TableHead>Status</TableHead>
                        <TableHead>Commit</TableHead>
                        <TableHead>Date</TableHead>
                        <TableHead>Faithfulness</TableHead>
                        <TableHead>Relevancy</TableHead>
                        <TableHead>Precision</TableHead>
                        <TableHead>Recall</TableHead>
                    </TableRow>
                </TableHeader>
                <TableBody>
                    {runs.map((run) => (
                        <TableRow key={run.id}>
                            <TableCell className="font-medium">{run.name || "Untitled Run"}</TableCell>
                            <TableCell>
                                <Badge variant={
                                    run.status === 'completed' ? 'default' :
                                        run.status === 'failed' ? 'destructive' : 'secondary'
                                }>
                                    {run.status}
                                </Badge>
                            </TableCell>
                            <TableCell>
                                {run.gitCommit ? (
                                    <div className="flex items-center gap-1 font-mono text-xs" title={run.gitCommit}>
                                        <GitCommit className="h-3 w-3 text-muted-foreground" />
                                        <span>{run.gitCommit.substring(0, 7)}</span>
                                    </div>
                                ) : (
                                    <span className="text-muted-foreground">-</span>
                                )}
                            </TableCell>
                            <TableCell>{format(new Date(run.createdAt), 'MMM d, yyyy HH:mm')}</TableCell>
                            <TableCell>{formatScore(run.avgFaithfulness)}</TableCell>
                            <TableCell>{formatScore(run.avgAnswerRelevancy)}</TableCell>
                            <TableCell>{formatScore(run.avgContextPrecision)}</TableCell>
                            <TableCell>{formatScore(run.avgContextRecall)}</TableCell>
                        </TableRow>
                    ))}
                    {runs.length === 0 && (
                        <TableRow>
                            <TableCell colSpan={8} className="h-24 text-center">
                                No evaluation runs found.
                            </TableCell>
                        </TableRow>
                    )}
                </TableBody>
            </Table>
        </div>
    )
}
