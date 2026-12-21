"use client"

import { useBillingInfoQuery, useOrgLimitsQuery } from "@/hooks/queries/use-admin"
import { useCreatePortalSession, useChangeTierMutation } from "@/hooks/mutations/use-admin-mutations"
import { useAuth } from "@/stores/auth-store"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { BillingCard } from "./ui/billing-card"
import { CreditCard, Shield } from "lucide-react"
import { toast } from "sonner"

// Tier pricing lookup (matches backend TIER_QUOTAS)
const TIER_PRICING: Record<string, { displayName: string; priceMonthly: number }> = {
    free: { displayName: 'Free', priceMonthly: 0 },
    starter: { displayName: 'Starter', priceMonthly: 15 },
    pro: { displayName: 'Pro', priceMonthly: 49 },
    business: { displayName: 'Business', priceMonthly: 199 },
}

const TIER_OPTIONS = ['free', 'starter', 'pro', 'business'] as const

interface OrganizationSettingsProps {
    org: { id: string; name: string; slug: string; subscriptionTier?: string } | null
}

/**
 * Organization settings component with General and Billing tabs.
 * Displays org details and billing information.
 */
export function OrganizationSettings({ org }: OrganizationSettingsProps) {
    const { user } = useAuth()
    const isSuperuser = user?.is_superuser === true
    const { data: billingInfo, isLoading: billingLoading } = useBillingInfoQuery(org?.id)
    const { data: orgLimits } = useOrgLimitsQuery(isSuperuser ? org?.id : undefined)
    const portalMutation = useCreatePortalSession()
    const changeTierMutation = useChangeTierMutation()

    const handlePortalClick = async () => {
        if (!org) return
        try {
            const url = await portalMutation.mutateAsync(org.id)
            window.open(url, '_blank')
        } catch (err) {
            console.error('[OrganizationSettings] Failed to open portal', err)
        }
    }

    const handleTierChange = async (newTier: string) => {
        if (!org) return
        try {
            const result = await changeTierMutation.mutateAsync({ orgId: org.id, tier: newTier })
            if (result.changed) {
                toast.success(`Tier changed from ${result.oldTier} to ${result.newTier}`)
            } else {
                toast.info('Tier unchanged')
            }
        } catch {
            toast.error('Failed to change tier')
        }
    }

    if (!org) {
        return (
            <div className="flex flex-col items-center justify-center h-40 gap-2">
                <div className="text-muted-foreground">No organization found</div>
                <p className="text-sm text-muted-foreground">
                    You need to be part of an organization to access these settings.
                </p>
            </div>
        )
    }

    // Get tier info from org or billing API fallback
    const tierKey = org.subscriptionTier || billingInfo?.subscription?.tier || 'free'
    const tierInfo = TIER_PRICING[tierKey] || TIER_PRICING.free
    const defaultPayment = billingInfo?.paymentMethods?.[0]

    return (
        <Tabs defaultValue="general" className="space-y-4">
            <TabsList>
                <TabsTrigger value="general">General</TabsTrigger>
                <TabsTrigger value="billing">Billing</TabsTrigger>
            </TabsList>

            <TabsContent value="general" className="space-y-4">
                <Card>
                    <CardHeader>
                        <CardTitle>Organization Details</CardTitle>
                        <CardDescription>
                            Manage your organization&apos;s profile and settings.
                        </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <div className="grid gap-2">
                            <Label htmlFor="name">Organization Name</Label>
                            <Input id="name" defaultValue={org.name} />
                        </div>
                        <div className="grid gap-2">
                            <Label htmlFor="slug">URL Slug</Label>
                            <Input id="slug" defaultValue={org.slug} disabled />
                        </div>
                        <Button>Save Changes</Button>
                    </CardContent>
                </Card>
            </TabsContent>

            <TabsContent value="billing" className="space-y-4">
                <Card>
                    <CardHeader>
                        <CardTitle>Billing</CardTitle>
                        <CardDescription>
                            Manage your billing information and subscription. View your current plan,
                            track usage against your limits, and manage payment methods.
                        </CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-6">

                        <div className="grid gap-4 md:grid-cols-2">
                            <BillingCard
                                title="Current Plan"
                                value={tierInfo.displayName}
                                subtitle={`$${tierInfo.priceMonthly}/month`}
                                loading={billingLoading}
                            />
                            <BillingCard
                                title="Usage This Month"
                                value={`${billingInfo?.usage?.percentUsed || 0}%`}
                                subtitle={`of ${billingInfo?.usage?.documents?.limit || 0} documents`}
                                loading={billingLoading}
                            />
                        </div>

                        <div className="space-y-2">
                            <Label>Payment Method</Label>
                            <div className="flex items-center gap-2 p-3 border rounded-md">
                                <CreditCard className="h-4 w-4 text-muted-foreground" />
                                {defaultPayment ? (
                                    <>
                                        <span className="text-muted-foreground">
                                            •••• •••• •••• {defaultPayment.last4}
                                        </span>
                                        <span className="text-xs text-muted-foreground ml-auto">
                                            Expires {defaultPayment.expMonth}/{defaultPayment.expYear}
                                        </span>
                                    </>
                                ) : (
                                    <span className="text-muted-foreground">No payment method on file</span>
                                )}
                            </div>
                        </div>

                        <div className="flex gap-2">
                            <Button variant="outline" onClick={handlePortalClick}>
                                Update Payment Method
                            </Button>
                            <Button variant="outline" onClick={handlePortalClick}>
                                Download Invoices
                            </Button>
                        </div>
                    </CardContent>
                </Card>

                {/* Superuser Tier Management */}
                {isSuperuser && (
                    <Card className="border-orange-500/30">
                        <CardHeader>
                            <CardTitle className="flex items-center gap-2">
                                <Shield className="w-4 h-4 text-orange-500" />
                                Superuser: Tier Management
                            </CardTitle>
                            <CardDescription>
                                Override this organization&apos;s subscription tier. Skips Stripe billing.
                            </CardDescription>
                        </CardHeader>
                        <CardContent className="space-y-4">
                            <div className="flex gap-2 flex-wrap">
                                {TIER_OPTIONS.map((tier) => {
                                    const info = TIER_PRICING[tier]
                                    const isCurrent = tierKey === tier
                                    return (
                                        <Button
                                            key={tier}
                                            variant={isCurrent ? "default" : "outline"}
                                            size="sm"
                                            disabled={isCurrent || changeTierMutation.isPending}
                                            onClick={() => handleTierChange(tier)}
                                        >
                                            {info.displayName}
                                            {info.priceMonthly > 0 && (
                                                <span className="ml-1 text-xs opacity-70">
                                                    ${info.priceMonthly}/mo
                                                </span>
                                            )}
                                        </Button>
                                    )
                                })}
                            </div>

                            {orgLimits && (
                                <div className="rounded-md border bg-muted/30 p-3 text-xs space-y-1">
                                    <p className="font-medium text-muted-foreground">Current quotas ({orgLimits.tier}):</p>
                                    <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-muted-foreground">
                                        <span>Documents: {orgLimits.quotas.maxDocuments}</span>
                                        <span>Queries/day: {orgLimits.quotas.dailyQueryLimit}</span>
                                        <span>Storage: {Math.round(orgLimits.quotas.storageLimitBytes / (1024 * 1024))} MB</span>
                                        <span>Uploads/day: {orgLimits.quotas.dailyUploadLimit === -1 ? 'Unlimited' : orgLimits.quotas.dailyUploadLimit}</span>
                                        <span>Pages/doc: {orgLimits.quotas.maxPagesPerDocument === -1 ? 'Unlimited' : orgLimits.quotas.maxPagesPerDocument}</span>
                                        <span>Retention: {orgLimits.quotas.retentionDays === -1 ? 'Unlimited' : `${orgLimits.quotas.retentionDays} days`}</span>
                                    </div>
                                    <div className="pt-1 border-t border-border mt-1">
                                        <span className="font-medium">Features: </span>
                                        {Object.entries(orgLimits.features).map(([k, v]) => (
                                            <span key={k} className={v ? 'text-green-600' : 'text-red-400'}>
                                                {k.replace(/([A-Z])/g, ' $1').replace(/_/g, ' ').trim()}{v ? ' \u2713' : ' \u2717'}{' '}
                                            </span>
                                        ))}
                                    </div>
                                </div>
                            )}
                        </CardContent>
                    </Card>
                )}
            </TabsContent>
        </Tabs>
    )
}
