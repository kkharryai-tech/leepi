/**
 * TanStack Query hooks for admin data — users, organizations, teams, RAGAS metrics, billing.
 *
 * Replaces all server state from the old admin-store.ts Zustand store.
 * No client state remains — the entire store is deleted.
 */

import { useQuery, useQueries } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'

// ─── Types (moved from admin-store.ts) ───

export interface User {
    id: string
    email: string
    isActive: boolean
    isSuperuser: boolean
    createdAt: string
    profile?: { fullName?: string }
    role?: string   // owner | admin | member | viewer
    orgId?: string
}

export interface Organization {
    id: string
    name: string
    slug: string
    subscriptionTier?: string
    memberCount?: number
}

export interface Team {
    id: string
    name: string
    description?: string
    memberCount?: number
}

export interface RagasMetrics {
    faithfulness: number | null
    answerRelevancy: number | null
    contextPrecision: number | null
    contextRecall: number | null
    totalEvaluations?: number
}

export interface TrendPoint {
    date: string
    faithfulness: number | null
    answerRelevancy: number | null
    contextPrecision: number | null
    contextRecall: number | null
    sampleSize: number
}

export interface OrgMetrics {
    orgId: string
    orgName: string
    avgFaithfulness: number | null
    avgAnswerRelevancy: number | null
    avgContextPrecision: number | null
    avgContextRecall: number | null
    evaluationCount: number
}

export interface RecentRun {
    id: string
    orgId: string
    name: string
    status: string
    avgFaithfulness: number | null
    avgAnswerRelevancy: number | null
    avgContextPrecision: number | null
    avgContextRecall: number | null
    sampleSize: number
    completedAt: string
}

export interface AdminRagasMetrics {
    current: RagasMetrics
    previous: RagasMetrics | null
    lastEvaluationAt: string | null
    trend: TrendPoint[]
    byOrganization: OrgMetrics[]
    recentRuns: RecentRun[]
}

export interface PaymentMethod {
    id: string
    last4: string
    brand: string
    expMonth: number
    expYear: number
    isDefault: boolean
}

export interface BillingInfo {
    subscription: {
        tier: string
        tierDisplayName: string
        priceMonthly: number
        status: string
    } | null
    usage: {
        documents: { current: number; limit: number }
        storage: { currentBytes: number; limitBytes: number }
        percentUsed: number
    } | null
    paymentMethods: PaymentMethod[]
}

// ─── Helpers ───

/** Fetches the first org ID for the current user. */
async function getOrgId(): Promise<string | null> {
    try {
        const response = await api.get('/tenants/organizations', { params: { page: 1 } })
        const orgs = response.data.items || []
        return orgs.length > 0 ? orgs[0].id : null
    } catch {
        return null
    }
}

// ─── Query Hooks ───

/**
 * Fetches organization members (users) for the current org.
 *
 * @param page - Page number (default 1)
 * @param search - Optional search filter (client-side)
 */
export function useUsersQuery(page = 1, search?: string) {
    return useQuery<User[]>({
        queryKey: queryKeys.admin.users(page, search),
        queryFn: async () => {
            const orgId = await getOrgId()
            if (!orgId) return []
            const response = await api.get(`/tenants/organizations/${orgId}/members`, {
                params: { page, per_page: 50 },
            })
            const members = (response.data.items || []).map((m: any) => ({
                id: m.userId,
                email: m.userEmail || '',
                isActive: true,
                isSuperuser: m.role === 'owner',
                createdAt: m.joinedAt || m.createdAt,
                profile: { fullName: m.userDisplayName || '' },
                role: m.role,
                orgId,
            }))
            if (search) {
                const lc = search.toLowerCase()
                return members.filter((u: User) =>
                    u.email.toLowerCase().includes(lc) ||
                    u.profile?.fullName?.toLowerCase().includes(lc)
                )
            }
            return members
        },
    })
}

/**
 * Fetches the list of organizations.
 *
 * @param page - Page number (default 1)
 * @param enabled - Whether the query should execute (default true)
 */
export function useOrganizationsQuery(page = 1, enabled = true) {
    return useQuery<Organization[]>({
        queryKey: queryKeys.admin.orgs(page),
        queryFn: async () => {
            const response = await api.get('/tenants/organizations', {
                params: { page },
            })
            return response.data.items
        },
        enabled,
    })
}

/**
 * Fetches teams for a given organization.
 *
 * @param orgId - Organization ID
 */
export function useTeamsQuery(orgId: string | undefined) {
    return useQuery<Team[]>({
        queryKey: queryKeys.admin.teams(orgId!),
        queryFn: async () => {
            const response = await api.get(`/tenants/organizations/${orgId}/teams`)
            return response.data.items
        },
        enabled: !!orgId,
    })
}

/**
 * Fetches RAGAS evaluation metrics.
 *
 * @param period - Number of days to look back (default 7)
 * @param enabled - Whether the query should execute (default true)
 */
export function useRagasMetricsQuery(period = 7, enabled = true) {
    return useQuery<AdminRagasMetrics>({
        queryKey: queryKeys.admin.ragasMetrics(period),
        queryFn: async () => {
            const response = await api.get('/admin/metrics/ragas', {
                params: { period },
            })
            return response.data
        },
        enabled,
    })
}

/**
 * Fetches billing info (subscription + usage + payment methods) in parallel.
 *
 * @param orgId - Organization ID
 */
export function useBillingInfoQuery(orgId: string | undefined) {
    return useQuery<BillingInfo | null>({
        queryKey: queryKeys.admin.billing(orgId!),
        queryFn: async () => {
            try {
                const [subRes, usageRes, methodsRes] = await Promise.all([
                    api.get('/billing/subscription', { params: { org_id: orgId } }),
                    api.get('/billing/quota', { params: { org_id: orgId } }),
                    api.get('/billing/payment-methods', { params: { org_id: orgId } }),
                ])
                return {
                    subscription: subRes.data,
                    usage: usageRes.data,
                    paymentMethods: methodsRes.data.paymentMethods || [],
                }
            } catch {
                // Graceful degradation — don't show error for billing
                return null
            }
        },
        enabled: !!orgId,
    })
}

// ─── Superuser Users (Cross-Org) ───

export interface SuperuserUser {
    id: string
    email: string
    isActive: boolean
    isSuperuser: boolean
    isVerified: boolean
    createdAt: string
    fullName?: string
}

export interface PaginatedResponse<T> {
    items: T[]
    total: number
    page: number
    perPage: number
    pages: number
}

/**
 * Fetches ALL users system-wide (superuser only).
 * Different from useUsersQuery which is org-scoped via /tenants/organizations/{orgId}/members.
 *
 * @param page - Page number (default 1)
 * @param search - Optional email search filter (server-side)
 * @param enabled - Whether the query should execute (default true)
 * @returns Paginated user list with total count
 */
export function useSuperuserUsersQuery(page = 1, search?: string, enabled = true) {
    return useQuery<PaginatedResponse<SuperuserUser>>({
        queryKey: queryKeys.admin.superuserUsers(page, search),
        queryFn: async () => {
            const params: Record<string, unknown> = { page, per_page: 20 }
            if (search) params.search = search
            const response = await api.get('/users', { params })
            return response.data
        },
        enabled,
    })
}

// ─── Superuser Organizations (Cross-Org) ───

export interface SuperuserOrg {
    id: string
    name: string
    slug: string
    subscriptionTier: string
    memberCount: number
    documentCount: number
    storageUsedBytes: number
    createdAt: string
}

/**
 * Fetches ALL organizations system-wide (superuser only).
 * Different from useOrganizationsQuery which returns only the current user's orgs.
 *
 * @param page - Page number (default 1)
 * @param search - Optional name/slug search filter (server-side)
 * @param enabled - Whether the query should execute (default true)
 * @returns Paginated organization list with counts
 */
export function useSuperuserOrgsQuery(page = 1, search?: string, enabled = true) {
    return useQuery<PaginatedResponse<SuperuserOrg>>({
        queryKey: queryKeys.admin.superuserOrgs(page, search),
        queryFn: async () => {
            const params: Record<string, unknown> = { page, per_page: 20 }
            if (search) params.search = search
            const response = await api.get('/admin/orgs', { params })
            return response.data
        },
        enabled,
    })
}

// ─── Org Limits (Superuser) ───

export interface OrgLimits {
    orgId: string
    orgName: string
    tier: string
    quotas: Record<string, number>
    features: Record<string, boolean>
}

/**
 * Fetches an org's tier + all quota/feature values (superuser only).
 *
 * @param orgId - Organization ID to inspect
 */
export function useOrgLimitsQuery(orgId: string | undefined) {
    return useQuery<OrgLimits>({
        queryKey: queryKeys.admin.orgLimits(orgId!),
        queryFn: async () => {
            const response = await api.get(`/admin/orgs/${orgId}/limits`)
            return response.data
        },
        enabled: !!orgId,
    })
}
