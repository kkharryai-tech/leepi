"use client"

import { useUsageQuota, usePopularDocuments } from "@/hooks/queries/use-usage"
import type { PopularDocument } from "@/hooks/queries/use-usage"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Progress } from "@/components/ui/progress"
import { Badge } from "@/components/ui/badge"
import { FileText, HardDrive, MessageSquare, Coins, ArrowUpRight } from "lucide-react"
import Link from "next/link"

/**
 * Formats bytes into a human-readable string (e.g., "15.0 MB").
 *
 * @param bytes - The number of bytes
 * @returns Formatted string with appropriate unit
 */
function formatBytes(bytes: number): string {
    if (bytes === 0) return "0 B"
    const units = ["B", "KB", "MB", "GB", "TB"]
    const i = Math.floor(Math.log(bytes) / Math.log(1024))
    const value = bytes / Math.pow(1024, i)
    return `${value.toFixed(1)} ${units[i]}`
}

/**
 * Formats a number with comma separators (e.g., 45000 → "45,000").
 *
 * @param n - The number to format
 * @returns Formatted string
 */
function formatNumber(n: number): string {
    return n.toLocaleString("en-US")
}

interface StatCardProps {
    title: string
    icon: React.ComponentType<{ className?: string }>
    used: number
    limit: number
    percentage: number
    formatValue?: (n: number) => string
}

/**
 * A stat card displaying usage with a progress bar.
 *
 * @param props - Card properties including title, icon, values, and formatter
 */
function StatCard({ title, icon: Icon, used, limit, percentage, formatValue = formatNumber }: StatCardProps) {
    const isUnlimited = limit === -1

    return (
        <Card className="shadow-sm">
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">{title}</CardTitle>
                <Icon className="h-4 w-4 text-muted-foreground" />
            </CardHeader>
            <CardContent>
                <div className="text-2xl font-bold">
                    {isUnlimited
                        ? <>{formatValue(used)} / <span className="text-muted-foreground">Unlimited</span></>
                        : `${formatValue(used)} / ${formatValue(limit)}`
                    }
                </div>
                {isUnlimited ? (
                    <p className="text-xs text-muted-foreground mt-2">Unlimited</p>
                ) : (
                    <Progress value={percentage} className="mt-2" />
                )}
            </CardContent>
        </Card>
    )
}

/**
 * Usage settings tab — displays org-scoped quota stats and popular documents.
 * Visible to all authenticated users in the Settings page.
 *
 * @returns The usage settings React component
 */
export function UsageSettings() {
    const { data: quota, isLoading: quotaLoading } = useUsageQuota()
    const { data: popularDocs = [], isLoading: docsLoading } = usePopularDocuments(5)

    if (quotaLoading || !quota) {
        return (
            <div className="space-y-6">
                <h2 className="text-2xl font-bold text-foreground">Usage</h2>
                <Card>
                    <CardContent className="flex h-32 items-center justify-center">
                        <p className="text-muted-foreground">Loading usage data...</p>
                    </CardContent>
                </Card>
            </div>
        )
    }

    const showUpgrade = quota.tier === "free" || quota.tier === "starter"

    return (
        <div className="space-y-6">
            {/* Header */}
            <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                    <h2 className="text-2xl font-bold text-foreground">Usage</h2>
                    {quota.tier && (
                        <Badge variant="secondary">{quota.tier}</Badge>
                    )}
                </div>
                {showUpgrade && (
                    <Link
                        href="/settings?tab=general"
                        className="inline-flex items-center gap-1 text-sm font-medium text-primary hover:text-primary/80 transition-colors"
                    >
                        Upgrade
                        <ArrowUpRight className="h-3.5 w-3.5" />
                    </Link>
                )}
            </div>

            {/* Stat Cards */}
            <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
                <StatCard
                    title="Documents"
                    icon={FileText}
                    used={quota.documentsCount}
                    limit={quota.maxDocuments}
                    percentage={quota.documentsPercentageUsed}
                />
                <StatCard
                    title="Storage"
                    icon={HardDrive}
                    used={quota.storageUsedBytes}
                    limit={quota.storageLimitBytes}
                    percentage={quota.storagePercentageUsed}
                    formatValue={formatBytes}
                />
                <StatCard
                    title="Queries Today"
                    icon={MessageSquare}
                    used={quota.queriesToday}
                    limit={quota.dailyQueryLimit}
                    percentage={quota.dailyQueryLimit > 0
                        ? Math.round((quota.queriesToday / quota.dailyQueryLimit) * 100)
                        : 0}
                />
                <StatCard
                    title="Tokens This Month"
                    icon={Coins}
                    used={quota.tokensUsedThisPeriod}
                    limit={quota.monthlyTokenLimit}
                    percentage={quota.tokensPercentageUsed}
                />
            </div>

            {/* Period Info */}
            <p className="text-xs text-muted-foreground/70">
                Billing period: {quota.periodStart} — {quota.periodEnd}
            </p>

            {/* Top Queried Sources */}
            <div>
                <h3 className="text-lg font-medium mb-3">Top Queried Sources</h3>
                {docsLoading ? (
                    <Card>
                        <CardContent className="flex h-20 items-center justify-center">
                            <p className="text-muted-foreground">Loading...</p>
                        </CardContent>
                    </Card>
                ) : popularDocs.length === 0 ? (
                    <Card>
                        <CardContent className="flex h-20 items-center justify-center">
                            <p className="text-muted-foreground">No queries yet</p>
                        </CardContent>
                    </Card>
                ) : (
                    <Card>
                        <CardContent className="p-0">
                            <table className="w-full text-sm">
                                <thead>
                                    <tr className="border-b">
                                        <th className="text-left p-3 font-medium text-muted-foreground">#</th>
                                        <th className="text-left p-3 font-medium text-muted-foreground">Source</th>
                                        <th className="text-right p-3 font-medium text-muted-foreground">Queries</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {popularDocs.map((doc: PopularDocument, i: number) => (
                                        <tr key={doc.documentId} className="border-b last:border-0">
                                            <td className="p-3 text-muted-foreground/70">{i + 1}</td>
                                            <td className="p-3">{doc.title}</td>
                                            <td className="p-3 text-right tabular-nums text-muted-foreground/90">{doc.queryCount}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </CardContent>
                    </Card>
                )}
            </div>
        </div>
    )
}
