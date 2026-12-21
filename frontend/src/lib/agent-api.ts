/**
 * Agent API client — thin wrapper over axios for agent endpoints.
 *
 * All calls go through /api/v1/agents/* which Next.js rewrites
 * proxy to the backend, which in turn delegates to agent-service.
 */
import api from '@/lib/api'

export interface AgentSource {
    type: 'youtube_url' | 'web_url' | 'file' | 'text'
    value: string
    label: string
}

export interface InputField {
    key: string
    label: string
    type: 'select' | 'number' | 'text' | 'textarea'
    required: boolean
    default: string | number | null
    options: string[]
    placeholder: string
}

export interface AgentInfo {
    slug: string
    displayName: string
    description: string
    icon: string
    category: string
    acceptedSources: string[]
    inputFields: InputField[]
    maxSources: number
}

export interface AgentRunResponse {
    executionId: string
    sections: Record<string, any>[]
    metadata: Record<string, any>
}

export const agentApi = {
    list: async (): Promise<AgentInfo[]> => {
        const res = await api.get<AgentInfo[]>('/agents')
        return res.data
    },

    get: async (slug: string): Promise<AgentInfo> => {
        const res = await api.get<AgentInfo>(`/agents/${slug}`)
        return res.data
    },

    run: async (
        slug: string,
        sources: AgentSource[],
        prompt: string,
        options: Record<string, any>,
    ): Promise<AgentRunResponse> => {
        const res = await api.post<AgentRunResponse>(`/agents/${slug}/run`, {
            sources,
            prompt,
            options,
        }, {
            timeout: 30_000, // Returns 202 immediately; frontend polls for results
        })
        return res.data
    },
}
