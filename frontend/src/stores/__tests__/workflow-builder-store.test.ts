/**
 * Tests for workflow-builder-store — view state, generate-and-run phase machine,
 * polling loop, error handling, and cache invalidation.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'

// Mock query-client (used for cache invalidation on success)
const mockInvalidateQueries = vi.fn()
vi.mock('@/lib/query-client', () => ({
    getQueryClient: () => ({
        invalidateQueries: mockInvalidateQueries,
    }),
}))

// Mock workflow-api (dynamic import)
const mockGenerateAndRunApi = vi.fn()
const mockGetExecution = vi.fn()
vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        generateAndRun: (...args: any[]) => mockGenerateAndRunApi(...args),
        getExecution: (...args: any[]) => mockGetExecution(...args),
    },
}))

import { useWorkflowBuilderStore } from '../workflow-builder-store'

const store = () => useWorkflowBuilderStore.getState()

describe('workflow-builder-store', () => {
    beforeEach(() => {
        // resetAllMocks clears mockResolvedValueOnce queues (clearAllMocks does NOT)
        vi.resetAllMocks()
        vi.useFakeTimers()
        useWorkflowBuilderStore.getState().reset()
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    // ─── Initial State ───

    it('should start with view=landing and idle phase', () => {
        expect(store().view).toBe('landing')
        expect(store().generateAndRunState.phase).toBe('idle')
        expect(store().runConfig).toBeNull()
    })

    // ─── View Actions ───

    it('setView should update view state', () => {
        store().setView('results')
        expect(store().view).toBe('results')
    })

    it('startRun should set view=run and store runConfig', () => {
        const config = { prompt: 'Analyze docs', displayName: 'Test', description: 'desc' }
        store().startRun(config)

        expect(store().view).toBe('run')
        expect(store().runConfig).toEqual(config)
    })

    it('backToLanding should reset all state', () => {
        store().startRun({ prompt: 'test', displayName: 'Test', description: 'desc' })
        store().backToLanding()

        expect(store().view).toBe('landing')
        expect(store().runConfig).toBeNull()
        expect(store().generateAndRunState.phase).toBe('idle')
    })

    it('reset should reset all state', () => {
        store().setView('results')
        store().reset()

        expect(store().view).toBe('landing')
        expect(store().generateAndRunState.phase).toBe('idle')
    })

    // ─── generateAndRun — Success Flow ───

    it('should transition through generating → running → done on success', async () => {
        mockGenerateAndRunApi.mockResolvedValueOnce({
            executionId: 'exec-1',
            customWorkflowId: 'cw-1',
            workflowName: 'Test Workflow',
            definition: { steps: [] },
            reasoning: 'Because',
        })

        mockGetExecution.mockResolvedValueOnce({
            status: 'completed',
            stepsCompleted: 3,
            stepsTotal: 3,
            checkpointState: { result: 'done' },
        })

        const promise = store().generateAndRun('Analyze this', ['doc-1'])

        // Should immediately be in generating phase
        expect(store().generateAndRunState.phase).toBe('generating')
        expect(store().view).toBe('results')

        // Drain all timers + microtasks (import → generateAndRunApi → getExecution → done)
        await vi.runAllTimersAsync()
        await promise

        expect(store().generateAndRunState.phase).toBe('done')
        expect(store().generateAndRunState.executionId).toBe('exec-1')
        expect(store().generateAndRunState.resultData).toEqual({ result: 'done' })
    })

    it('should update progress during polling', async () => {
        mockGenerateAndRunApi.mockResolvedValueOnce({
            executionId: 'exec-1',
            customWorkflowId: 'cw-1',
            workflowName: 'Test',
            definition: {},
            reasoning: '',
        })

        mockGetExecution
            .mockResolvedValueOnce({ status: 'running', stepsCompleted: 1, stepsTotal: 4 })
            .mockResolvedValueOnce({ status: 'completed', stepsCompleted: 4, stepsTotal: 4, checkpointState: {} })

        const promise = store().generateAndRun('Test', ['doc-1'])

        // Drain all timers — polls run to completion
        await vi.runAllTimersAsync()
        await promise

        // Both polls ran: first running(1/4), then completed(4/4)
        expect(mockGetExecution).toHaveBeenCalledTimes(2)
        expect(store().generateAndRunState.phase).toBe('done')
    })

    it('should invalidate workflows.custom and workflows.quota on success', async () => {
        mockGenerateAndRunApi.mockResolvedValueOnce({
            executionId: 'exec-1', customWorkflowId: 'cw-1', workflowName: 'T', definition: {}, reasoning: '',
        })
        mockGetExecution.mockResolvedValueOnce({
            status: 'completed', stepsCompleted: 1, stepsTotal: 1, checkpointState: {},
        })

        const promise = store().generateAndRun('Test', [])
        await vi.runAllTimersAsync()
        await promise

        expect(mockInvalidateQueries).toHaveBeenCalledTimes(2)
    })

    // ─── generateAndRun — Error Flows ───

    it('should set phase=error on failed execution', async () => {
        mockGenerateAndRunApi.mockResolvedValueOnce({
            executionId: 'exec-1', customWorkflowId: 'cw-1', workflowName: 'T', definition: {}, reasoning: '',
        })
        mockGetExecution.mockResolvedValueOnce({
            status: 'failed', errorMessage: 'Step 2 failed', stepsCompleted: 1, stepsTotal: 3,
        })

        const promise = store().generateAndRun('Test', [])
        await vi.runAllTimersAsync()
        await promise

        expect(store().generateAndRunState.phase).toBe('error')
        expect(store().generateAndRunState.errorMsg).toBe('Step 2 failed')
    })

    it('should set phase=error on cancelled execution', async () => {
        mockGenerateAndRunApi.mockResolvedValueOnce({
            executionId: 'exec-1', customWorkflowId: 'cw-1', workflowName: 'T', definition: {}, reasoning: '',
        })
        mockGetExecution.mockResolvedValueOnce({
            status: 'cancelled', stepsCompleted: 0, stepsTotal: 3,
        })

        const promise = store().generateAndRun('Test', [])
        await vi.runAllTimersAsync()
        await promise

        expect(store().generateAndRunState.phase).toBe('error')
        expect(store().generateAndRunState.errorMsg).toContain('cancelled')
    })

    it('should set phase=error on API error with detail message', async () => {
        mockGenerateAndRunApi.mockRejectedValueOnce({
            response: { data: { detail: 'Quota exceeded' } },
        })

        const promise = store().generateAndRun('Test', [])
        await vi.runAllTimersAsync()
        await promise

        expect(store().generateAndRunState.phase).toBe('error')
        expect(store().generateAndRunState.errorMsg).toBe('Quota exceeded')
    })

    it('should set phase=error on generic API error', async () => {
        mockGenerateAndRunApi.mockRejectedValueOnce(new Error('Network error'))

        const promise = store().generateAndRun('Test', [])
        await vi.runAllTimersAsync()
        await promise

        expect(store().generateAndRunState.phase).toBe('error')
        expect(store().generateAndRunState.errorMsg).toBe('Network error')
    })

    // ─── runAgain ───

    it('runAgain should navigate to RunPanel with existing runConfig', () => {
        const runConfig = { prompt: 'Original prompt', displayName: 'Test', description: 'desc' }
        useWorkflowBuilderStore.setState({
            runConfig,
            generateAndRunState: {
                phase: 'done' as const,
                prompt: 'Original prompt',
                documentIds: ['doc-1', 'doc-2'],
                definition: null,
                reasoning: '',
                executionId: null,
                customWorkflowId: null,
                workflowName: null,
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: '',
            },
        })

        store().runAgain()

        // Should navigate to RunPanel instead of immediately re-executing
        expect(store().view).toBe('run')
        expect(store().runConfig).toEqual(runConfig)
    })

    it('runAgain should create runConfig from generateAndRunState when no existing runConfig', () => {
        useWorkflowBuilderStore.setState({
            runConfig: null,
            generateAndRunState: {
                phase: 'done' as const,
                prompt: 'Original prompt',
                documentIds: ['doc-1', 'doc-2'],
                definition: null,
                reasoning: '',
                executionId: null,
                customWorkflowId: null,
                workflowName: 'my_workflow',
                progress: { current: 0, total: 0 },
                resultData: null,
                errorMsg: '',
            },
        })

        store().runAgain()

        expect(store().view).toBe('run')
        expect(store().runConfig).toEqual({
            prompt: 'Original prompt',
            displayName: 'my_workflow',
            description: '',
        })
    })

    // ─── showSavedResults ───

    it('showSavedResults should set view=results with done phase', () => {
        store().showSavedResults({
            executionId: 'exec-1',
            customWorkflowId: 'cwf-1',
            workflowName: 'my_wf',
            prompt: 'Analyze docs',
            documentIds: ['doc-1'],
            resultData: { sections: [] },
            displayName: 'My Workflow',
            description: 'A workflow',
        })

        expect(store().view).toBe('results')
        expect(store().generateAndRunState.phase).toBe('done')
        expect(store().generateAndRunState.executionId).toBe('exec-1')
        expect(store().generateAndRunState.customWorkflowId).toBe('cwf-1')
        expect(store().generateAndRunState.resultData).toEqual({ sections: [] })
        expect(store().runConfig).toEqual(
            expect.objectContaining({ displayName: 'My Workflow', description: 'A workflow' }),
        )
    })
})
