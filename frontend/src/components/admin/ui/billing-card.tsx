"use client"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"

interface BillingCardProps {
    title: string
    value: string | number
    subtitle: string
    loading?: boolean
}

/**
 * Reusable card component for displaying billing statistics.
 * Used in Organization > Billing tab for plan and usage display.
 */
export function BillingCard({ title, value, subtitle, loading }: BillingCardProps) {
    return (
        <Card>
            <CardHeader className="pb-2">
                <CardTitle className="text-sm font-medium">{title}</CardTitle>
            </CardHeader>
            <CardContent>
                {loading ? (
                    <>
                        <Skeleton className="h-8 w-20 mb-1" />
                        <Skeleton className="h-3 w-32" />
                    </>
                ) : (
                    <>
                        <div className="text-2xl font-bold">{value}</div>
                        <p className="text-xs text-muted-foreground">{subtitle}</p>
                    </>
                )}
            </CardContent>
        </Card>
    )
}
