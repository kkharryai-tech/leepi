import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { RagasMetrics } from "@/hooks/queries/use-evaluation"

interface RagasMetricsCardProps {
    metrics: RagasMetrics | null
    title: string
}

export function RagasMetricsCard({ metrics, title }: RagasMetricsCardProps) {
    if (!metrics) return null

    const formatScore = (score: number | null) => {
        if (score === null) return "N/A"
        return (score * 100).toFixed(1) + "%"
    }

    return (
        <Card>
            <CardHeader>
                <CardTitle>{title}</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-4">
                <div className="space-y-1">
                    <p className="text-sm font-medium text-muted-foreground">Faithfulness</p>
                    <p className="text-2xl font-bold">{formatScore(metrics.faithfulness)}</p>
                </div>
                <div className="space-y-1">
                    <p className="text-sm font-medium text-muted-foreground">Answer Relevancy</p>
                    <p className="text-2xl font-bold">{formatScore(metrics.answerRelevancy)}</p>
                </div>
                <div className="space-y-1">
                    <p className="text-sm font-medium text-muted-foreground">Context Precision</p>
                    <p className="text-2xl font-bold">{formatScore(metrics.contextPrecision)}</p>
                </div>
                <div className="space-y-1">
                    <p className="text-sm font-medium text-muted-foreground">Context Recall</p>
                    <p className="text-2xl font-bold">{formatScore(metrics.contextRecall)}</p>
                </div>
            </CardContent>
        </Card>
    )
}
