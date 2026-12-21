import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { PromptManager } from '../prompt-manager'
import { usePromptsQuery } from '@/hooks/queries/use-intelligence'
import { useCreatePrompt, useUpdatePrompt, useDeletePrompt } from '@/hooks/mutations/use-intelligence-mutations'

vi.mock('@/hooks/queries/use-intelligence', () => ({
    usePromptsQuery: vi.fn()
}))

vi.mock('@/hooks/mutations/use-intelligence-mutations', () => ({
    useCreatePrompt: vi.fn(),
    useUpdatePrompt: vi.fn(),
    useDeletePrompt: vi.fn()
}))

describe('PromptManager', () => {
    const mockCreateMutateAsync = vi.fn()
    const mockUpdateMutateAsync = vi.fn()
    const mockDeleteMutateAsync = vi.fn()

    const mockPrompts = [
        {
            id: '1',
            name: 'Default QA',
            systemPrompt: 'You are a helpful assistant.',
            userPromptTemplate: 'Context: {context}\nQuestion: {query}',
            templateType: 'qa',
            variables: [],
            isDefault: true,
            createdAt: '2024-01-01T00:00:00Z'
        },
        {
            id: '2',
            name: 'Creative Writer',
            systemPrompt: 'You are a creative writer.',
            userPromptTemplate: 'Context: {context}\nTopic: {query}',
            templateType: 'custom',
            variables: [],
            isDefault: false,
            createdAt: '2024-01-02T00:00:00Z'
        }
    ]

    beforeEach(() => {
        vi.clearAllMocks()
            ; (usePromptsQuery as any).mockReturnValue({
                data: mockPrompts,
                isLoading: false
            })
            ; (useCreatePrompt as any).mockReturnValue({
                mutateAsync: mockCreateMutateAsync
            })
            ; (useUpdatePrompt as any).mockReturnValue({
                mutateAsync: mockUpdateMutateAsync
            })
            ; (useDeletePrompt as any).mockReturnValue({
                mutateAsync: mockDeleteMutateAsync
            })
    })

    it('renders the list of prompts', () => {
        render(<PromptManager />)
        expect(screen.getByText('Default QA')).toBeInTheDocument()
        expect(screen.getByText('Creative Writer')).toBeInTheDocument()
    })

    it('opens create dialog when "New Template" is clicked', () => {
        render(<PromptManager />)
        fireEvent.click(screen.getByText('New Template'))
        expect(screen.getByText('Create Prompt Template')).toBeInTheDocument()
    })

    // TODO: Fix dropdown interaction test
    // it('calls deletePrompt when delete button is clicked', async () => {
    //     render(<PromptManager />)
    //     const menuTriggers = screen.getAllByText('Open menu')
    //     fireEvent.click(menuTriggers[1])
    //     const deleteButton = await screen.findByText('Delete')
    //     fireEvent.click(deleteButton)
    //     const confirmButton = screen.getAllByText('Delete')[1]
    //     fireEvent.click(confirmButton)
    //     await waitFor(() => {
    //         expect(mockDeleteMutateAsync).toHaveBeenCalledWith('2')
    //     })
    // })
})
