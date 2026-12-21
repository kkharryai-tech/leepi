/**
 * TanStack Query mutation hooks for workflow operations — delete saved workflow.
 *
 * Execution mutations stay in workflow-store.ts (complex polling + side effects).
 */

import { useMutation, useQueryClient } from '@tanstack/react-query'
import { queryKeys } from '@/lib/query-keys'
import { workflowApi } from '@/lib/workflow-api'
import { toast } from 'sonner'
import { getErrorMessage } from '@/lib/error-utils'

/**
 * Deletes a saved custom workflow.
 * Invalidates the custom workflows query on success.
 */
export function useDeleteSavedWorkflow() {
    const queryClient = useQueryClient()
    return useMutation<void, Error, string>({
        mutationFn: async (id: string) => {
            await workflowApi.deleteCustomWorkflow(id)
        },
        onSuccess: () => {
            queryClient.invalidateQueries({ queryKey: queryKeys.workflows.custom() })
        },
        onError: (err) => {
            toast.error(getErrorMessage(err, 'Failed to delete workflow'))
        },
    })
}
