/**
 * Tests for StudioSuggestionPill — visual pill component that bridges Chat → Studio.
 */

import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { StudioSuggestionPill } from '../studio-suggestion-pill'
import type { StudioSuggestion } from '@/lib/studio-suggestion-classifier'

// Mock next/navigation
const mockPush = vi.fn()
vi.mock('next/navigation', () => ({
    useRouter: () => ({ push: mockPush }),
}))

// Mock workflow-builder-store
const mockStartRun = vi.fn()
vi.mock('@/stores/workflow-builder-store', () => ({
    useWorkflowBuilderStore: {
        getState: () => ({ startRun: mockStartRun }),
    },
}))

const MOCK_SUGGESTION: StudioSuggestion = {
    template: {
        id: 'flashcard_generator',
        name: 'flashcard_generator',
        displayName: 'Flashcard Generator',
        description: 'Generate flashcards from your documents',
        prompt: 'Create comprehensive flashcards',
    } as any,
    actionLabel: 'Create flashcards in Studio',
    confidence: 0.84,
    matchedIntent: 'study',
}

beforeEach(() => {
    vi.clearAllMocks()
})

describe('StudioSuggestionPill', () => {
    it('renders the action label', () => {
        render(<StudioSuggestionPill suggestion={MOCK_SUGGESTION} selectedDocumentIds={[]} />)
        expect(screen.getByText('Create flashcards in Studio')).toBeTruthy()
    })

    it('calls startRun with correct config including documentIds and navigates on click', () => {
        render(<StudioSuggestionPill suggestion={MOCK_SUGGESTION} selectedDocumentIds={['doc-1', 'doc-2']} />)
        fireEvent.click(screen.getByRole('button'))

        expect(mockStartRun).toHaveBeenCalledWith({
            prompt: 'Create comprehensive flashcards',
            displayName: 'Flashcard Generator',
            description: 'Generate flashcards from your documents',
            documentIds: ['doc-1', 'doc-2'],
        })
        expect(mockPush).toHaveBeenCalledWith('/studio')
    })

    it('passes empty documentIds when no docs selected', () => {
        render(<StudioSuggestionPill suggestion={MOCK_SUGGESTION} selectedDocumentIds={[]} />)
        fireEvent.click(screen.getByRole('button'))

        expect(mockStartRun).toHaveBeenCalledWith(
            expect.objectContaining({ documentIds: [] })
        )
    })

    it('renders with sparkles icon', () => {
        const { container } = render(<StudioSuggestionPill suggestion={MOCK_SUGGESTION} selectedDocumentIds={[]} />)
        // Lucide renders SVGs — check for the svg element within the button
        const svg = container.querySelector('svg')
        expect(svg).toBeTruthy()
    })

    it('renders arrow icon', () => {
        const { container } = render(<StudioSuggestionPill suggestion={MOCK_SUGGESTION} selectedDocumentIds={[]} />)
        // Should have at least 2 SVGs (sparkles + arrow)
        const svgs = container.querySelectorAll('svg')
        expect(svgs.length).toBeGreaterThanOrEqual(2)
    })
})
