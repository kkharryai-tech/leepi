import { describe, it, expect, vi, beforeEach } from 'vitest'
import { useWorkflowStore } from '../workflow-store'
import { workflowApi } from '@/lib/workflow-api'
import { toast } from 'sonner'

vi.mock('@/lib/workflow-api', () => ({
    workflowApi: {
        executeWorkflow: vi.fn(),
        getExecution: vi.fn(),
        cancelExecution: vi.fn(),
    },
}))

vi.mock('sonner', () => ({
    toast: {
        error: vi.fn(),
        success: vi.fn(),
        info: vi.fn(),
    },
}))

const INITIAL_STATE = {
    selectedWorkflow: null,
    selectedVertical: null,
    isExecuting: false,
    executionId: null,
    currentStep: 0,
    stepsTotal: 0,
    stepNames: [] as string[],
    result: null,
    error: null,
}

describe('workflow-store', () => {
    beforeEach(() => {
        vi.clearAllMocks()
        useWorkflowStore.setState(INITIAL_STATE)
    })

    describe('executeWorkflow', () => {
        it('sets isExecuting and calls API', async () => {
            const mockWorkflow = { name: 'diagnosis_coder', description: 'Code diagnoses' }
            useWorkflowStore.setState({ selectedWorkflow: mockWorkflow })

            ;(workflowApi.executeWorkflow as any).mockResolvedValue({
                executionId: 'exec-1',
                status: 'pending',
            })
            // Poll returns completed immediately
            ;(workflowApi.getExecution as any).mockResolvedValue({
                id: 'exec-1',
                status: 'completed',
                stepsCompleted: 3,
                stepsTotal: 3,
                executionTimeMs: 1200,
                checkpointState: { content: 'Done' },
            })

            await useWorkflowStore.getState().executeWorkflow('test query', ['doc-1'])

            expect(workflowApi.executeWorkflow).toHaveBeenCalledWith({
                workflowName: 'diagnosis_coder',
                query: 'test query',
                documentIds: ['doc-1'],
            })

            const state = useWorkflowStore.getState()
            expect(state.isExecuting).toBe(false)
            expect(state.result).not.toBeNull()
            expect(state.result?.status).toBe('completed')
        })

        it('stores result on completed execution', async () => {
            useWorkflowStore.setState({
                selectedWorkflow: { name: 'flashcard_generator', description: 'Gen' },
            })

            ;(workflowApi.executeWorkflow as any).mockResolvedValue({
                executionId: 'exec-2',
                status: 'pending',
            })
            ;(workflowApi.getExecution as any).mockResolvedValue({
                id: 'exec-2',
                status: 'completed',
                stepsCompleted: 2,
                stepsTotal: 2,
                executionTimeMs: 800,
                checkpointState: { flashcards: ['card1', 'card2'] },
            })

            await useWorkflowStore.getState().executeWorkflow('make cards', [])

            const { result } = useWorkflowStore.getState()
            expect(result?.stepsCompleted).toBe(2)
            expect(result?.executionTimeMs).toBe(800)
            expect(result?.structuredData).toEqual({ flashcards: ['card1', 'card2'] })
        })
    })

    describe('pollExecution', () => {
        it('updates currentStep during polling', async () => {
            ;(workflowApi.getExecution as any)
                .mockResolvedValueOnce({
                    id: 'exec-3',
                    status: 'running',
                    stepsCompleted: 1,
                    stepsTotal: 4,
                })
                .mockResolvedValueOnce({
                    id: 'exec-3',
                    status: 'completed',
                    stepsCompleted: 4,
                    stepsTotal: 4,
                    executionTimeMs: 2000,
                    checkpointState: null,
                })

            await useWorkflowStore.getState().pollExecution('exec-3')

            expect(workflowApi.getExecution).toHaveBeenCalledTimes(2)
            expect(useWorkflowStore.getState().isExecuting).toBe(false)
        })

        it('stops on terminal status (failed)', async () => {
            ;(workflowApi.getExecution as any).mockResolvedValue({
                id: 'exec-4',
                status: 'failed',
                stepsCompleted: 2,
                stepsTotal: 5,
                errorMessage: 'LLM timeout',
            })

            await useWorkflowStore.getState().pollExecution('exec-4')

            const state = useWorkflowStore.getState()
            expect(state.isExecuting).toBe(false)
            expect(state.error).toBe('LLM timeout')
            expect(state.currentStep).toBe(2)
            expect(workflowApi.getExecution).toHaveBeenCalledTimes(1)
        })

        it('uses exponential backoff delays', async () => {
            const realSetTimeout = globalThis.setTimeout
            const delays: number[] = []
            vi.spyOn(globalThis, 'setTimeout').mockImplementation(((fn: any, ms: number) => {
                delays.push(ms)
                return realSetTimeout(fn, 0) // Execute immediately for test speed
            }) as any)

            ;(workflowApi.getExecution as any)
                .mockResolvedValueOnce({ id: 'e', status: 'running', stepsCompleted: 0, stepsTotal: 3 })
                .mockResolvedValueOnce({ id: 'e', status: 'running', stepsCompleted: 1, stepsTotal: 3 })
                .mockResolvedValueOnce({ id: 'e', status: 'running', stepsCompleted: 2, stepsTotal: 3 })
                .mockResolvedValueOnce({ id: 'e', status: 'completed', stepsCompleted: 3, stepsTotal: 3, executionTimeMs: 500, checkpointState: null })

            await useWorkflowStore.getState().pollExecution('e')

            // 3 delays (one between each poll pair, no delay after final completed)
            expect(delays).toEqual([1000, 1000, 2000])

            vi.restoreAllMocks()
        })
    })

    describe('executeWorkflow 429 handling', () => {
        it('shows quota exceeded toast on 429 with quota detail', async () => {
            useWorkflowStore.setState({
                selectedWorkflow: { name: 'diagnosis_coder', description: 'Code diagnoses' },
            })

            ;(workflowApi.executeWorkflow as any).mockRejectedValue({
                response: {
                    status: 402,
                    data: {
                        detail: 'Monthly workflow quota exceeded. Upgrade your plan for more workflow runs.',
                        error_code: 'TIER_LIMIT',
                        required_tier: 'starter',
                        feature: 'workflow_quota',
                    },
                },
            })

            await useWorkflowStore.getState().executeWorkflow('test', ['doc-1'])

            expect(toast.error).toHaveBeenCalledWith('Plan upgrade required', expect.objectContaining({
                description: expect.stringContaining('workflow quota'),
            }))
            expect(useWorkflowStore.getState().isExecuting).toBe(false)
            expect(useWorkflowStore.getState().error).toBeNull()
        })

        it('shows tier limit toast on concurrency limit', async () => {
            useWorkflowStore.setState({
                selectedWorkflow: { name: 'diagnosis_coder', description: 'Code diagnoses' },
            })

            ;(workflowApi.executeWorkflow as any).mockRejectedValue({
                response: {
                    status: 402,
                    data: {
                        detail: "You've reached the concurrent workflow limit on your plan. Upgrade for more parallel executions.",
                        error_code: 'TIER_LIMIT',
                        required_tier: 'pro',
                        feature: 'workflow_concurrency',
                    },
                },
            })

            await useWorkflowStore.getState().executeWorkflow('test', ['doc-1'])

            expect(toast.error).toHaveBeenCalledWith('Plan upgrade required', expect.objectContaining({
                description: expect.stringContaining('concurrent workflow limit'),
            }))
            expect(useWorkflowStore.getState().isExecuting).toBe(false)
            expect(useWorkflowStore.getState().error).toBeNull()
        })
    })

    describe('clearSelection', () => {
        it('resets selection and execution state', () => {
            useWorkflowStore.setState({
                selectedWorkflow: { name: 'test', description: 'desc' },
                selectedVertical: 'healthcare',
                isExecuting: true,
                executionId: 'exec-5',
                result: { status: 'completed', result: null, structuredData: null, stepsCompleted: 1, executionTimeMs: 100 },
                error: 'some error',
                currentStep: 3,
                stepsTotal: 5,
            })

            useWorkflowStore.getState().clearSelection()

            const state = useWorkflowStore.getState()
            expect(state.selectedWorkflow).toBeNull()
            expect(state.selectedVertical).toBeNull()
            expect(state.isExecuting).toBe(false)
            expect(state.executionId).toBeNull()
            expect(state.result).toBeNull()
            expect(state.error).toBeNull()
            expect(state.currentStep).toBe(0)
            expect(state.stepsTotal).toBe(0)
        })
    })
})
