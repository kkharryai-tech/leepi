import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { ModelConfig } from '../model-config'
import { useRAGConfigQuery } from '@/hooks/queries/use-intelligence'
import { useUpdateRAGConfig } from '@/hooks/mutations/use-intelligence-mutations'

vi.mock('@/hooks/queries/use-intelligence', () => ({
    useRAGConfigQuery: vi.fn()
}))

vi.mock('@/hooks/mutations/use-intelligence-mutations', () => ({
    useUpdateRAGConfig: vi.fn()
}))

// Mock ResizeObserver
global.ResizeObserver = class ResizeObserver {
    observe() { }
    unobserve() { }
    disconnect() { }
}

// Mock PointerEvent
class MockPointerEvent extends Event {
    button: number;
    ctrlKey: boolean;
    pointerType: string;

    constructor(type: string, props: PointerEventInit) {
        super(type, props);
        this.button = props.button || 0;
        this.ctrlKey = props.ctrlKey || false;
        this.pointerType = props.pointerType || 'mouse';
    }
}
window.PointerEvent = MockPointerEvent as any;
window.HTMLElement.prototype.scrollIntoView = vi.fn();
window.HTMLElement.prototype.releasePointerCapture = vi.fn();
window.HTMLElement.prototype.hasPointerCapture = vi.fn();

describe('ModelConfig', () => {
    const mockMutateAsync = vi.fn()

    const mockConfig = {
        default_model: 'gpt-4',
        default_temperature: 0.7,
        default_top_k: 5,
        rerank_enabled: true,
        min_relevance_score: 0.5,
        default_max_tokens: 1000,
        default_strategy: 'simple',
        hallucination_check_enabled: false,
        relevance_check_enabled: false,
        toxicity_check_enabled: false,
        max_context_tokens: 4000,
        include_metadata: true,
        query_expansion_enabled: false,
        query_expansion_use_llm: false,
        query_expansion_variations: 3,
        dynamic_k_enabled: false,
        min_k: 3,
        max_k: 10
    }

    beforeEach(() => {
        vi.clearAllMocks()
            ; (useRAGConfigQuery as any).mockReturnValue({
                data: mockConfig,
                isLoading: false
            })
            ; (useUpdateRAGConfig as any).mockReturnValue({
                mutateAsync: mockMutateAsync
            })
    })

    it('renders the configuration form', () => {
        render(<ModelConfig />)
        expect(screen.getByLabelText(/Model/i)).toBeInTheDocument()
        expect(screen.getByText(/Temperature/i)).toBeInTheDocument()
        expect(screen.getByLabelText(/Top K/i)).toBeInTheDocument()
    })

    it('calls updateRAGConfig when form is submitted', async () => {
        render(<ModelConfig />)

        // Test Top K input which is a standard input
        const topKInput = screen.getByLabelText(/Top K/i)
        fireEvent.change(topKInput, { target: { value: '10' } })

        const saveButton = screen.getByText(/Save Changes/i)
        fireEvent.click(saveButton)

        await waitFor(() => {
            expect(mockMutateAsync).toHaveBeenCalledWith(expect.objectContaining({
                default_top_k: 10
            }))
        })
    })

    it('shows loading state', () => {
        (useRAGConfigQuery as any).mockReturnValue({
            data: null,
            isLoading: true
        })

        render(<ModelConfig />)
        expect(screen.getByTestId('loading-skeleton')).toBeInTheDocument()
    })
})
