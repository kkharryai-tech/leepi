import api from '@/lib/api'
import { transformResponseKeys } from '@/lib/api-transformer'

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface WorkflowInfo {
    name: string
    description: string
    stepNames: string[]
}

export interface VerticalWithWorkflows {
    vertical: string
    workflows: WorkflowInfo[]
}

export interface ExecuteWorkflowRequest {
    workflowName: string
    query: string
    documentIds: string[]
    idempotencyKey?: string
}

export interface ExecuteWorkflowResponse {
    executionId: string
    status: string
    cached?: boolean
}

export interface WorkflowExecution {
    id: string
    workflowName: string
    vertical: string
    status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled'
    stepsCompleted: number
    stepsTotal: number
    executionTimeMs: number | null
    checkpointState: Record<string, any> | null
    errorMessage: string | null
    inputQuery: string | null
    documentIds: string[] | null
    customWorkflowId: string | null
    structuredData: Record<string, any> | null
    createdAt: string
    updatedAt: string
}

/** A single typed section in structured JSON output (SmartCardRenderer). */
export interface OutputSection {
    id: string
    type: 'header' | 'text' | 'key_value' | 'table' | 'metric' | 'list'
        | 'alert' | 'checklist' | 'timeline' | 'flashcard' | 'quiz' | 'citation'
        | 'chart_bar' | 'chart_pie' | 'chart_line'
    title: string
    order: number
    data: Record<string, any>
}

export interface WorkflowResultResponse {
    status: string
    result: { content: string } | null
    structuredData: Record<string, any> | null
    structuredSections?: OutputSection[] | null
    stepsCompleted: number
    executionTimeMs: number
    checklistResults?: ChecklistItem[]
    format?: 'markdown' | 'json' | 'table' | 'checklist' | 'pdf' | 'structured_json'
    partialResults?: Record<string, any>[]
}

export interface ChecklistItem {
    label: string
    passed: boolean
    detail?: string
}

export interface QuotaResponse {
    remaining: number
    limit: number
    used: number
    month: string
}

export interface WorkflowListResponse {
    items: WorkflowExecution[]
    total: number
}

// ---------------------------------------------------------------------------
// Generate-and-Run Types
// ---------------------------------------------------------------------------

export interface GenerateAndRunRequest {
    prompt: string
    verticalHint?: string
    documentIds?: string[]
}

export interface GenerateAndRunResponse {
    definition: Record<string, any>
    reasoning: string
    validation: { valid: boolean; errors: string[]; warnings: string[] }
    executionId: string
    customWorkflowId: string | null
    workflowName: string
}

// ---------------------------------------------------------------------------
// Custom Workflow Types (Phase 16 — Visual Builder Backend)
// ---------------------------------------------------------------------------

export interface CustomWorkflow {
    id: string
    name: string
    vertical: string
    description: string
    definition: Record<string, any>
    is_published: boolean
    created_at: string | null
    updated_at: string | null
}

export interface CustomWorkflowListResponse {
    items: CustomWorkflow[]
    total: number
    offset: number
    limit: number
}

// ---------------------------------------------------------------------------
// Share Types
// ---------------------------------------------------------------------------

export interface ShareResponse {
    shareToken: string
    shareUrl: string
    expiresAt: string | null
    accessCount: number
    createdAt: string
}

export interface ShareStatus {
    isShared: boolean
    shareToken: string | null
    shareUrl: string | null
    accessCount: number
}

export interface SharedExecutionResponse {
    workflowName: string
    vertical: string
    status: string
    inputQuery: string | null
    sections: Record<string, any>[]
    executionTimeMs: number | null
    createdAt: string
    shareToken: string
}

export interface GalleryItemResponse {
    shareToken: string
    title: string
    vertical: string | null
    sectionTypes: string[]
    accessCount: number
    creatorDisplayName: string | null
    createdAt: string
}

export interface GalleryListResponse {
    items: GalleryItemResponse[]
    total: number
    offset: number
    limit: number
}

// ---------------------------------------------------------------------------
// API methods — maps to backend /api/v1/workflows/* endpoints
// ---------------------------------------------------------------------------

export const workflowApi = {
    listWorkflows: async (verticalFilter?: string): Promise<Record<string, WorkflowInfo[]>> => {
        const params = verticalFilter ? { vertical: verticalFilter } : {}
        const response = await api.get('/workflows/', { params })
        // Transform snake_case step_names from backend to camelCase stepNames
        const data = response.data as Record<string, any[]>
        const result: Record<string, WorkflowInfo[]> = {}
        for (const [vertical, workflows] of Object.entries(data)) {
            result[vertical] = workflows.map((w: any) => ({
                name: w.name,
                description: w.description,
                stepNames: w.step_names || [],
            }))
        }
        return result
    },

    executeWorkflow: async (request: ExecuteWorkflowRequest): Promise<ExecuteWorkflowResponse> => {
        const response = await api.post('/workflows/execute', request)
        return response.data
    },

    getExecution: async (id: string): Promise<WorkflowExecution> => {
        const response = await api.get(`/workflows/executions/${id}`)
        return response.data
    },

    listExecutions: async (page: number = 1, pageSize: number = 20): Promise<WorkflowListResponse> => {
        const response = await api.get('/workflows/executions', {
            params: { page, page_size: pageSize },
        })
        return response.data
    },

    getQuota: async (): Promise<QuotaResponse> => {
        const response = await api.get('/workflows/quota')
        return response.data
    },

    cancelExecution: async (id: string): Promise<{ cancelled: boolean }> => {
        const response = await api.post(`/workflows/executions/${id}/cancel`)
        return response.data
    },

    exportPptx: async (executionId: string, filename?: string): Promise<void> => {
        const response = await api.get(`/workflows/executions/${executionId}/export/pptx`, {
            responseType: 'blob',
        })
        const blob = new Blob([response.data], {
            type: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
        })
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `workflow_export.pptx`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    generateAndRun: async (request: GenerateAndRunRequest): Promise<GenerateAndRunResponse> => {
        const response = await api.post('/workflows/generate-and-run', request)
        return response.data
    },

    // -----------------------------------------------------------------------
    // Custom Workflows
    // -----------------------------------------------------------------------

    listCustomWorkflows: async (
        page: number = 1,
        pageSize: number = 20,
        vertical?: string,
        slim?: boolean,
    ): Promise<CustomWorkflowListResponse> => {
        const params: Record<string, any> = { page, page_size: pageSize }
        if (vertical) params.vertical = vertical
        if (slim) params.slim = true
        const response = await api.get('/workflows/custom', { params })
        return response.data
    },

    getCustomWorkflow: async (id: string): Promise<CustomWorkflow> => {
        const response = await api.get(`/workflows/custom/${id}`)
        return response.data
    },

    getLatestExecution: async (customWorkflowId: string): Promise<{ execution: WorkflowExecution | null }> => {
        const response = await api.get(`/workflows/custom/${customWorkflowId}/latest-execution`)
        return response.data
    },

    deleteCustomWorkflow: async (id: string): Promise<void> => {
        await api.delete(`/workflows/custom/${id}`)
    },

    // -----------------------------------------------------------------------
    // Sharing
    // -----------------------------------------------------------------------

    createShare: async (executionId: string, expiresInHours?: number): Promise<ShareResponse> => {
        const response = await api.post(`/workflows/executions/${executionId}/share`, {
            expires_in_hours: expiresInHours ?? null,
        })
        return response.data
    },

    revokeShare: async (executionId: string): Promise<void> => {
        await api.delete(`/workflows/executions/${executionId}/share`)
    },

    getShareStatuses: async (executionIds: string[]): Promise<Record<string, ShareStatus>> => {
        const response = await api.get('/workflows/executions/share-statuses', {
            params: { ids: executionIds.join(',') },
        })
        return response.data
    },

    /** Fetch a shared execution (public, no auth). */
    getSharedExecution: async (token: string): Promise<SharedExecutionResponse> => {
        const response = await fetch(`/api/v1/workflows/shared/${token}`)
        if (!response.ok) throw new Error(`Share not found (${response.status})`)
        const raw = await response.json()
        return transformResponseKeys<SharedExecutionResponse>(raw)
    },

    // -----------------------------------------------------------------------
    // Gallery (public, no auth)
    // -----------------------------------------------------------------------

    getGalleryItems: async (params: {
        offset?: number
        limit?: number
        sort?: 'trending' | 'newest'
        vertical?: string
    }): Promise<GalleryListResponse> => {
        const query = new URLSearchParams()
        if (params.offset) query.set('offset', String(params.offset))
        if (params.limit) query.set('limit', String(params.limit))
        if (params.sort) query.set('sort', params.sort)
        if (params.vertical) query.set('vertical', params.vertical)
        const response = await fetch(`/api/v1/workflows/shared/gallery?${query}`)
        if (!response.ok) throw new Error(`Gallery fetch failed (${response.status})`)
        const raw = await response.json()
        return transformResponseKeys<GalleryListResponse>(raw)
    },

    getGalleryVerticals: async (): Promise<string[]> => {
        const response = await fetch('/api/v1/workflows/shared/gallery/verticals')
        if (!response.ok) return []
        return response.json()
    },

    updateGalleryListing: async (executionId: string, body: {
        isGalleryListed: boolean
        galleryTitle?: string
        creatorDisplayName?: string
    }): Promise<void> => {
        await api.patch(`/workflows/executions/${executionId}/share/gallery`, {
            is_gallery_listed: body.isGalleryListed,
            gallery_title: body.galleryTitle,
            creator_display_name: body.creatorDisplayName,
        })
    },

    // -----------------------------------------------------------------------
    // Exports (authenticated)
    // -----------------------------------------------------------------------

    exportPdf: async (executionId: string, filename?: string): Promise<void> => {
        const response = await api.get(`/workflows/executions/${executionId}/export/pdf`, {
            responseType: 'blob',
        })
        const blob = new Blob([response.data], { type: 'application/pdf' })
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `workflow_export.pdf`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    exportCsv: async (executionId: string, filename?: string): Promise<void> => {
        const response = await api.get(`/workflows/executions/${executionId}/export/csv`, {
            responseType: 'blob',
        })
        const blob = new Blob([response.data], { type: 'text/csv' })
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `workflow_export.csv`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    // -----------------------------------------------------------------------
    // Public exports (shared, no auth)
    // -----------------------------------------------------------------------

    exportSharedPdf: async (token: string, filename?: string): Promise<void> => {
        const response = await fetch(`/api/v1/workflows/shared/${token}/export/pdf`)
        if (!response.ok) throw new Error('PDF export failed')
        const blob = await response.blob()
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `shared_export.pdf`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    exportSharedCsv: async (token: string, filename?: string): Promise<void> => {
        const response = await fetch(`/api/v1/workflows/shared/${token}/export/csv`)
        if (!response.ok) throw new Error('CSV export failed')
        const blob = await response.blob()
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `shared_export.csv`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    exportSharedPptx: async (token: string, filename?: string): Promise<void> => {
        const response = await fetch(`/api/v1/workflows/shared/${token}/export/pptx`)
        if (!response.ok) throw new Error('PPTX export failed')
        const blob = await response.blob()
        const url = window.URL.createObjectURL(blob)
        const link = document.createElement('a')
        link.href = url
        link.download = filename || `shared_export.pptx`
        document.body.appendChild(link)
        link.click()
        document.body.removeChild(link)
        window.URL.revokeObjectURL(url)
    },

    // -----------------------------------------------------------------------
    // Nano-App: Section Editing
    // -----------------------------------------------------------------------

    updateSection: async (
        executionId: string,
        sectionId: string,
        data: Record<string, any>,
    ): Promise<WorkflowExecution> => {
        const response = await api.patch(
            `/workflows/executions/${executionId}/sections/${sectionId}`,
            { data },
        )
        return response.data
    },
}
