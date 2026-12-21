/**
 * TanStack Query mutation hooks for chat operations — feedback.
 *
 * Message sending and WS interactions stay in chat-store.ts.
 */

import { useMutation } from '@tanstack/react-query'
import api from '@/lib/api'
import { useChat } from '@/stores/chat-store'
import { toast } from 'sonner'

/**
 * Submits thumbs-up/down feedback on a chat message.
 * Updates the message's feedbackRating in the Zustand store on success.
 */
export function useSubmitFeedback() {
    return useMutation<
        void,
        Error,
        { messageId: string; rating: 1 | -1 }
    >({
        mutationFn: async ({ messageId, rating }) => {
            const messages = useChat.getState().messages
            const message = messages.find(m => m.id === messageId)
            if (!message) return

            // Toggle: if same rating clicked again, retract (send 0)
            const actualRating = message.feedbackRating === rating ? 0 : rating
            await api.post(`/chat/messages/${messageId}/feedback`, { rating: actualRating })

            // Update local message state
            useChat.setState((state) => ({
                messages: state.messages.map(m =>
                    m.id === messageId
                        ? { ...m, feedbackRating: actualRating === 0 ? null : actualRating }
                        : m
                ),
            }))
        },
        onError: () => {
            toast.error('Failed to submit feedback')
        },
    })
}
