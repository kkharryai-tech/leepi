"use client"

import { Fragment, useEffect, useState } from "react"
import { useSuperuserOrgsQuery, useOrgLimitsQuery, type SuperuserOrg } from "@/hooks/queries/use-admin"
import { useChangeTierMutation } from "@/hooks/mutations/use-admin-mutations"
import { Card, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Badge } from "@/components/ui/badge"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogFooter,
    DialogHeader,
    DialogTitle,
} from "@/components/ui/dialog"
import { Search, ChevronLeft, ChevronRight, ChevronDown, ChevronUp } from "lucide-react"

/** Tier badge color mapping. */
const TIER_COLORS: Record<string, string> = {
    free: "bg-gray-100 text-gray-700 border-gray-200",
    starter: "bg-blue-100 text-blue-700 border-blue-200",
    pro: "bg-purple-100 text-purple-700 border-purple-200",
    business: "bg-orange-100 text-orange-700 border-orange-200",
}

/**
 * Formats bytes into a human-readable string.
 *
 * @param bytes - Number of bytes
 * @returns Formatted string (e.g., "10.0 MB")
 */
function formatBytes(bytes: number): string {
    if (bytes === 0) return "0 B"
    const units = ["B", "KB", "MB", "GB", "TB"]
    const i = Math.floor(Math.log(bytes) / Math.log(1024))
    return `${(bytes / Math.pow(1024, i)).toFixed(1)} ${units[i]}`
}

const ALL_TIERS = ["free", "starter", "pro", "business"]

/**
 * Superuser-only organization management — shows ALL orgs system-wide.
 * Supports search, pagination, and expandable row with tier override.
 *
 * @returns The superuser organizations management component
 */
export function SuperuserOrganizations() {
    const [page, setPage] = useState(1)
    const [search, setSearch] = useState("")
    const [debouncedSearch, setDebouncedSearch] = useState<string | undefined>(undefined)
    const [expandedOrgId, setExpandedOrgId] = useState<string | null>(null)
    const [tierOverrideTarget, setTierOverrideTarget] = useState<{ orgId: string; tier: string } | null>(null)

    const { data, isLoading } = useSuperuserOrgsQuery(page, debouncedSearch, true)
    const { data: orgLimits } = useOrgLimitsQuery(expandedOrgId || undefined)
    const changeTierMutation = useChangeTierMutation()

    // Debounce search (500ms)
    useEffect(() => {
        const timer = setTimeout(() => {
            setDebouncedSearch(search || undefined)
            setPage(1)
        }, 500)
        return () => clearTimeout(timer)
    }, [search])

    const handleTierChange = async () => {
        if (tierOverrideTarget) {
            await changeTierMutation.mutateAsync(tierOverrideTarget)
            setTierOverrideTarget(null)
        }
    }

    const toggleExpand = (orgId: string) => {
        setExpandedOrgId((prev) => (prev === orgId ? null : orgId))
    }

    const total = data?.total ?? 0
    const totalPages = data?.pages ?? 0
    const orgs = data?.items ?? []

    if (isLoading && !data) {
        return (
            <div className="space-y-6">
                <h2 className="text-2xl font-bold text-foreground">Organizations</h2>
                <Card>
                    <CardContent className="flex h-32 items-center justify-center">
                        <p className="text-muted-foreground">Loading organizations...</p>
                    </CardContent>
                </Card>
            </div>
        )
    }

    return (
        <div className="space-y-6">
            {/* Header */}
            <div className="flex items-center gap-3">
                <h2 className="text-2xl font-bold text-foreground">Organizations</h2>
                <Badge variant="secondary">{total}</Badge>
            </div>

            {/* Search */}
            <div className="relative w-72">
                <Search className="absolute left-2 top-2.5 h-4 w-4 text-muted-foreground" />
                <Input
                    placeholder="Search by name..."
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="pl-8"
                />
            </div>

            {/* Table */}
            <div className="rounded-md border">
                <Table>
                    <TableHeader>
                        <TableRow>
                            <TableHead className="w-8"></TableHead>
                            <TableHead>Name</TableHead>
                            <TableHead>Tier</TableHead>
                            <TableHead>Members</TableHead>
                            <TableHead>Documents</TableHead>
                            <TableHead>Storage</TableHead>
                            <TableHead>Created</TableHead>
                        </TableRow>
                    </TableHeader>
                    <TableBody>
                        {orgs.map((org: SuperuserOrg) => (
                            <Fragment key={org.id}>
                                <TableRow
                                    className="cursor-pointer"
                                    onClick={() => toggleExpand(org.id)}
                                >
                                    <TableCell>
                                        {expandedOrgId === org.id
                                            ? <ChevronUp className="h-4 w-4 text-muted-foreground" />
                                            : <ChevronDown className="h-4 w-4 text-muted-foreground" />}
                                    </TableCell>
                                    <TableCell className="font-medium">
                                        <div className="flex flex-col">
                                            <span className="text-foreground">{org.name}</span>
                                            <span className="text-xs text-muted-foreground/70 font-normal">{org.slug}</span>
                                        </div>
                                    </TableCell>
                                    <TableCell>
                                        <Badge className={TIER_COLORS[org.subscriptionTier] || ""}>
                                            {org.subscriptionTier}
                                        </Badge>
                                    </TableCell>
                                    <TableCell>{org.memberCount}</TableCell>
                                    <TableCell>{org.documentCount}</TableCell>
                                    <TableCell className="text-muted-foreground">
                                        {formatBytes(org.storageUsedBytes)}
                                    </TableCell>
                                    <TableCell className="text-muted-foreground/70 text-xs">
                                        {new Date(org.createdAt).toLocaleDateString()}
                                    </TableCell>
                                </TableRow>

                                {/* Expanded detail row */}
                                {expandedOrgId === org.id && (
                                    <TableRow key={`${org.id}-detail`}>
                                        <TableCell colSpan={7} className="bg-muted/50 p-4">
                                            <div className="space-y-4">
                                                {/* Tier Override */}
                                                <div>
                                                    <h4 className="text-sm font-medium mb-2">Change Tier</h4>
                                                    <div className="flex gap-2">
                                                        {ALL_TIERS.map((tier) => (
                                                            <Button
                                                                key={tier}
                                                                variant={org.subscriptionTier === tier ? "default" : "outline"}
                                                                size="sm"
                                                                disabled={org.subscriptionTier === tier}
                                                                onClick={(e) => {
                                                                    e.stopPropagation()
                                                                    setTierOverrideTarget({ orgId: org.id, tier })
                                                                }}
                                                            >
                                                                {tier}
                                                            </Button>
                                                        ))}
                                                    </div>
                                                </div>

                                                {/* Quota Details */}
                                                {orgLimits && expandedOrgId === org.id && (
                                                    <div>
                                                        <h4 className="text-sm font-medium mb-2">Quotas</h4>
                                                        <div className="grid grid-cols-2 md:grid-cols-3 gap-2 text-sm">
                                                            {Object.entries(orgLimits.quotas).map(([key, value]) => (
                                                                <div key={key} className="flex justify-between bg-background rounded px-2 py-1">
                                                                    <span className="text-muted-foreground">
                                                                        {key.replace(/_/g, " ")}
                                                                    </span>
                                                                    <span className="font-medium">
                                                                        {value === -1 ? "Unlimited" : value.toLocaleString()}
                                                                    </span>
                                                                </div>
                                                            ))}
                                                        </div>
                                                    </div>
                                                )}

                                                {/* Features */}
                                                {orgLimits && expandedOrgId === org.id && (
                                                    <div>
                                                        <h4 className="text-sm font-medium mb-2">Features</h4>
                                                        <div className="flex flex-wrap gap-2">
                                                            {Object.entries(orgLimits.features).map(([key, enabled]) => (
                                                                <Badge
                                                                    key={key}
                                                                    variant={enabled ? "default" : "secondary"}
                                                                >
                                                                    {key.replace(/_/g, " ")}:{" "}
                                                                    {enabled ? "ON" : "OFF"}
                                                                </Badge>
                                                            ))}
                                                        </div>
                                                    </div>
                                                )}
                                            </div>
                                        </TableCell>
                                    </TableRow>
                                )}
                            </Fragment>
                        ))}
                        {orgs.length === 0 && (
                            <TableRow>
                                <TableCell colSpan={7} className="h-24 text-center">
                                    <p className="text-muted-foreground">No organizations found.</p>
                                </TableCell>
                            </TableRow>
                        )}
                    </TableBody>
                </Table>
            </div>

            {/* Pagination */}
            {totalPages > 1 && (
                <div className="flex items-center justify-between">
                    <p className="text-sm text-muted-foreground">
                        Page {page} of {totalPages}
                    </p>
                    <div className="flex gap-2">
                        <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setPage((p) => Math.max(1, p - 1))}
                            disabled={page <= 1}
                        >
                            <ChevronLeft className="h-4 w-4 mr-1" />
                            Previous
                        </Button>
                        <Button
                            variant="outline"
                            size="sm"
                            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                            disabled={page >= totalPages}
                        >
                            Next
                            <ChevronRight className="h-4 w-4 ml-1" />
                        </Button>
                    </div>
                </div>
            )}

            {/* Tier Override Confirmation Dialog */}
            <Dialog open={!!tierOverrideTarget} onOpenChange={(open) => !open && setTierOverrideTarget(null)}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>Change Tier</DialogTitle>
                        <DialogDescription>
                            Change this organization&apos;s tier to <strong>{tierOverrideTarget?.tier}</strong>?
                            This bypasses Stripe billing.
                        </DialogDescription>
                    </DialogHeader>
                    <DialogFooter>
                        <Button variant="outline" onClick={() => setTierOverrideTarget(null)}>
                            Cancel
                        </Button>
                        <Button onClick={handleTierChange}>
                            Confirm
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    )
}
