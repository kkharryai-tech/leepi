"use client"

import { Suspense, useEffect, useState, useCallback } from "react"
import { useRouter, useSearchParams } from "next/navigation"
import { useAuth } from "@/stores/auth-store"
import { useOrganizationsQuery, useRagasMetricsQuery } from "@/hooks/queries/use-admin"
import { useEvaluationRuns, useStartEvaluation } from "@/hooks/queries/use-evaluation"
import { SettingsSidebar } from "@/components/settings/settings-sidebar"
import { ProfileSettings } from "@/components/settings/profile-settings"
import { AppearanceSettings } from "@/components/settings/appearance-settings"
import dynamic from "next/dynamic"
import { UsageSettings } from "@/components/settings/usage-settings"

// Admin-only components — loaded on demand (only superusers/admins see these tabs)
const OrganizationSettings = dynamic(() => import("@/components/admin/organization-settings").then(m => ({ default: m.OrganizationSettings })), { ssr: false })
const PeopleManagement = dynamic(() => import("@/components/admin/people-management").then(m => ({ default: m.PeopleManagement })), { ssr: false })
const SystemOverview = dynamic(() => import("@/components/admin/system-overview").then(m => ({ default: m.SystemOverview })), { ssr: false })
const SystemLogs = dynamic(() => import("@/components/admin/system-logs").then(m => ({ default: m.SystemLogs })), { ssr: false })
const EvaluationRunsTable = dynamic(() => import("@/components/admin/evaluation/evaluation-runs-table").then(m => ({ default: m.EvaluationRunsTable })), { ssr: false })
const SuperuserUsers = dynamic(() => import("@/components/admin/superuser-users").then(m => ({ default: m.SuperuserUsers })), { ssr: false })
const SuperuserOrganizations = dynamic(() => import("@/components/admin/superuser-organizations").then(m => ({ default: m.SuperuserOrganizations })), { ssr: false })
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Play, BarChart3 } from "lucide-react"
import { cn } from "@/lib/utils"
import api from "@/lib/api"

const ACCOUNT_TABS = ["profile", "appearance", "usage"]
const WORKSPACE_TABS = ["general", "members"]
const SYSTEM_TABS = ["overview", "users", "organizations", "logs", "evaluation"]

function SettingsContent() {
    const router = useRouter()
    const searchParams = useSearchParams()
    const { user } = useAuth()

    const [isOrgAdmin, setIsOrgAdmin] = useState(false)
    const [accessChecked, setAccessChecked] = useState(false)

    const isSuperuser = user?.is_superuser === true
    const rawTab = searchParams.get("tab") || "profile"

    const isEvaluationTab = rawTab === "evaluation" && isSuperuser
    const { data: runs = [] } = useEvaluationRuns(1, isEvaluationTab)
    const startEvaluationMutation = useStartEvaluation()

    // Validate tab against user's role
    const activeTab = (() => {
        if (ACCOUNT_TABS.includes(rawTab)) return rawTab
        if (WORKSPACE_TABS.includes(rawTab) && isOrgAdmin) return rawTab
        if (SYSTEM_TABS.includes(rawTab) && isSuperuser) return rawTab
        return "profile"
    })()

    // TanStack Query auto-fetches when enabled
    const { data: organizations = [] } = useOrganizationsQuery(1, accessChecked && isOrgAdmin)
    const { data: ragasMetrics } = useRagasMetricsQuery(
        7,
        activeTab === "evaluation" && isSuperuser,
    )

    // Check org membership role (ported from admin/page.tsx)
    useEffect(() => {
        async function checkRole() {
            if (isSuperuser) {
                setIsOrgAdmin(true)
                setAccessChecked(true)
                return
            }
            try {
                const orgRes = await api.get("/tenants/organizations", { params: { page: 1 } })
                const orgs = orgRes.data.items || []
                if (orgs.length > 0) {
                    const membersRes = await api.get(
                        `/tenants/organizations/${orgs[0].id}/members`,
                        { params: { per_page: 100 } }
                    )
                    const me = (membersRes.data.items || []).find(
                        (m: { userId: string; role: string }) => m.userId === user?.id
                    )
                    if (me && ["owner", "admin"].includes(me.role)) {
                        setIsOrgAdmin(true)
                    }
                }
            } catch {
                // If fetch fails, no admin access
            }
            setAccessChecked(true)
        }
        if (user) checkRole()
        else setAccessChecked(true)
    }, [user, isSuperuser])

    const handleTabChange = useCallback((tab: string) => {
        router.replace(`/settings?tab=${tab}`, { scroll: false })
    }, [router])

    // All visible tabs for mobile bar
    const visibleTabs = [
        ...ACCOUNT_TABS.map(id => ({ id, label: id === "profile" ? "Profile" : id === "appearance" ? "Appearance" : "Usage" })),
        ...(isOrgAdmin ? WORKSPACE_TABS.map(id => ({ id, label: id === "general" ? "General" : "Members" })) : []),
        ...(isSuperuser ? SYSTEM_TABS.map(id => {
            const labels: Record<string, string> = { overview: "Overview", users: "Users", organizations: "Orgs", logs: "Logs", evaluation: "Evaluation" }
            return { id, label: labels[id] || id }
        }) : []),
    ]

    const org = organizations[0] || null

    return (
        <div className="flex flex-col md:flex-row h-full">
            {/* Desktop sidebar */}
            <div className="hidden md:block w-60 border-r border-border bg-card/50 overflow-y-auto p-4 shrink-0">
                <h1 className="text-lg font-bold text-foreground mb-6 px-3">Settings</h1>
                <SettingsSidebar
                    activeTab={activeTab}
                    onTabChange={handleTabChange}
                    isOrgAdmin={isOrgAdmin}
                    isSuperuser={isSuperuser}
                />
            </div>

            {/* Mobile tab bar — scrollable horizontal, no absolute positioning */}
            <div className="md:hidden border-b border-border bg-background shrink-0">
                <div className="flex overflow-x-auto px-4 py-2 gap-2 scrollbar-none">
                    {visibleTabs.map(tab => (
                        <button
                            key={tab.id}
                            onClick={() => handleTabChange(tab.id)}
                            className={cn(
                                "px-3 py-2 rounded-lg text-sm whitespace-nowrap transition-colors shrink-0",
                                activeTab === tab.id
                                    ? "bg-primary/10 text-primary font-medium"
                                    : "text-muted-foreground hover:text-foreground"
                            )}
                        >
                            {tab.label}
                        </button>
                    ))}
                </div>
            </div>

            {/* Content area */}
            <div className="flex-1 overflow-y-auto p-3 sm:p-4 md:p-8">
                <div className="max-w-4xl">
                    {activeTab === "profile" && <ProfileSettings />}
                    {activeTab === "appearance" && <AppearanceSettings />}
                    {activeTab === "usage" && <UsageSettings />}
                    {activeTab === "general" && isOrgAdmin && (
                        <OrganizationSettings org={org} />
                    )}
                    {activeTab === "members" && isOrgAdmin && (
                        <PeopleManagement org={org} />
                    )}
                    {activeTab === "overview" && isSuperuser && <SystemOverview />}
                    {activeTab === "users" && isSuperuser && <SuperuserUsers />}
                    {activeTab === "organizations" && isSuperuser && <SuperuserOrganizations />}
                    {activeTab === "logs" && isSuperuser && <SystemLogs />}
                    {activeTab === "evaluation" && isSuperuser && (
                        <div className="space-y-6">
                            <div className="flex items-center justify-between">
                                <div>
                                    <h2 className="text-2xl font-bold text-foreground">RAG Evaluation</h2>
                                    <p className="text-muted-foreground mt-1">RAGAS metrics and evaluation runs</p>
                                </div>
                                <Button onClick={() => startEvaluationMutation.mutate({ name: "Manual Run", sampleSize: 10 })}>
                                    <Play className="mr-2 h-4 w-4" />
                                    Run Evaluation
                                </Button>
                            </div>

                            {ragasMetrics ? (
                                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
                                    {[
                                        { label: "Faithfulness", value: ragasMetrics.current.faithfulness, sub: `${ragasMetrics.current.totalEvaluations} evaluations` },
                                        { label: "Answer Relevancy", value: ragasMetrics.current.answerRelevancy, sub: "Across all organizations" },
                                        { label: "Context Precision", value: ragasMetrics.current.contextPrecision, sub: "Last 7 days" },
                                        { label: "Context Recall", value: ragasMetrics.current.contextRecall, sub: "System-wide average" },
                                    ].map((metric) => (
                                        <Card key={metric.label} className="shadow-sm">
                                            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                                                <CardTitle className="text-sm font-medium">{metric.label}</CardTitle>
                                                <BarChart3 className="h-4 w-4 text-muted-foreground" />
                                            </CardHeader>
                                            <CardContent>
                                                <div className="text-2xl font-bold">
                                                    {metric.value !== null
                                                        ? `${(metric.value * 100).toFixed(1)}%`
                                                        : "-"}
                                                </div>
                                                <p className="text-xs text-muted-foreground">{metric.sub}</p>
                                            </CardContent>
                                        </Card>
                                    ))}
                                </div>
                            ) : (
                                <Card>
                                    <CardContent className="flex h-32 items-center justify-center">
                                        <p className="text-muted-foreground">Loading RAGAS metrics...</p>
                                    </CardContent>
                                </Card>
                            )}

                            <div className="pt-4">
                                <h3 className="mb-4 text-lg font-medium">Recent Evaluation Runs</h3>
                                <EvaluationRunsTable runs={runs} />
                            </div>
                        </div>
                    )}
                </div>
            </div>
        </div>
    )
}

export default function SettingsPage() {
    return (
        <Suspense fallback={
            <div className="flex items-center justify-center h-40">
                <div className="text-muted-foreground">Loading settings...</div>
            </div>
        }>
            <SettingsContent />
        </Suspense>
    )
}
