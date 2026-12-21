/**
 * TanStack Query mutation hooks for admin operations — user/team CRUD, billing portal.
 *
 * Each mutation invalidates the relevant query cache on success.
 */

import { useMutation, useQueryClient } from '@tanstack/react-query'
import api from '@/lib/api'
import { queryKeys } from '@/lib/query-keys'
import type { User, Team } from '@/hooks/queries/use-admin'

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

// ─── User Mutations ───

/**
 * Invites a new user (org member) by email.
 *
 * @returns UseMutationResult for creating/inviting a user
 */
export function useCreateUser() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (data: Partial<User>) => {
            const orgId = await getOrgId()
            if (!orgId) throw new Error('No organization found')
            await api.post(`/tenants/organizations/${orgId}/invitations`, {
                email: data.email,
                role: data.role || 'member',
            })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

/**
 * Updates a user's role within the organization.
 *
 * @returns UseMutationResult for updating a user
 */
export function useUpdateUser() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ userId, data }: { userId: string; data: Partial<User> }) => {
            const orgId = data.orgId || await getOrgId()
            if (!orgId) throw new Error('No organization found')
            await api.patch(`/tenants/organizations/${orgId}/members/${userId}`, {
                role: data.role,
            })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

/**
 * Removes a user (member) from the organization.
 *
 * @returns UseMutationResult for deleting a user
 */
export function useDeleteUser() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (userId: string) => {
            const orgId = await getOrgId()
            if (!orgId) throw new Error('No organization found')
            await api.delete(`/tenants/organizations/${orgId}/members/${userId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

// ─── Team Mutations ───

/**
 * Creates a new team in the organization.
 *
 * @returns UseMutationResult for creating a team
 */
export function useCreateTeam() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ orgId, name, description }: { orgId: string; name: string; description?: string }) => {
            await api.post(`/tenants/organizations/${orgId}/teams`, { name, description })
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

/**
 * Updates an existing team's details.
 *
 * @returns UseMutationResult for updating a team
 */
export function useUpdateTeam() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ orgId, teamId, data }: { orgId: string; teamId: string; data: Partial<Team> }) => {
            await api.patch(`/tenants/organizations/${orgId}/teams/${teamId}`, data)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

/**
 * Deletes a team from the organization.
 *
 * @returns UseMutationResult for deleting a team
 */
export function useDeleteTeam() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ orgId, teamId }: { orgId: string; teamId: string }) => {
            await api.delete(`/tenants/organizations/${orgId}/teams/${teamId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

// ─── Billing Mutations ───

/**
 * Creates a Stripe billing portal session and returns the URL.
 *
 * @returns UseMutationResult where data is the portal URL string
 */
export function useCreatePortalSession() {
    return useMutation({
        mutationFn: async (orgId: string) => {
            const response = await api.post('/billing/portal/session', {
                returnUrl: window.location.href,
            }, { params: { org_id: orgId } })
            return response.data.url as string
        },
    })
}

// ─── Superuser User Management ───

/**
 * Updates a user's properties system-wide (superuser only).
 * Supports toggling is_active, is_superuser, is_verified.
 *
 * @returns UseMutationResult for patching a user
 */
export function useAdminUpdateUser() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async ({ userId, data }: { userId: string; data: Record<string, unknown> }) => {
            const response = await api.patch(`/users/${userId}`, data)
            return response.data
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

/**
 * Soft-deletes a user system-wide (superuser only).
 *
 * @returns UseMutationResult for deleting a user
 */
export function useAdminDeleteUser() {
    const queryClient = useQueryClient()
    return useMutation({
        mutationFn: async (userId: string) => {
            await api.delete(`/users/${userId}`)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.all })
        },
    })
}

// ─── Superuser Tier Management ───

interface ChangeTierResult {
    orgId: string
    orgName: string
    oldTier: string
    newTier: string
    changed: boolean
}

/**
 * Changes an org's subscription tier (superuser only).
 *
 * @returns UseMutationResult with old/new tier info
 */
export function useChangeTierMutation() {
    const queryClient = useQueryClient()
    return useMutation<ChangeTierResult, Error, { orgId: string; tier: string }>({
        mutationFn: async ({ orgId, tier }) => {
            const response = await api.patch(`/admin/orgs/${orgId}/tier`, { tier })
            return response.data
        },
        onSuccess: (_data, variables) => {
            queryClient.invalidateQueries({ queryKey: queryKeys.admin.orgs() })
            queryClient.invalidateQueries({
                queryKey: queryKeys.admin.orgLimits(variables.orgId),
            })
        },
    })
}
