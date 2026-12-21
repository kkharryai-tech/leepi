/**
 * TanStack Query hooks for chat data — sessions list.
 *
 * Message loading and WS streaming stay in chat-store.ts (complex side effects).
 */

import { useQuery } from '@tanstack/react-query'
import { queryKeys } from '@/lib/query-keys'
import api from '@/lib/api'
import { useAuth } from '@/stores/auth-store'
import type { Session } from '@/types/chat'

/**
 * Fetches the list of chat sessions.
 *
 * @returns Query result with Session[]
 */
export function useChatSessionsQuery() {
    const { isAuthenticated } = useAuth()
    return useQuery<Session[]>({
        queryKey: queryKeys.chat.sessions(),
        queryFn: async () => {
            const response = await api.get('/chat/sessions/')
            return response.data.items || []
        },
        enabled: isAuthenticated,
    })
}
