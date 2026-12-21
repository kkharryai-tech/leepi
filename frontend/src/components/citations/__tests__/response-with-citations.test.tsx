import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import '@testing-library/jest-dom'
import { ResponseWithCitations } from '../ResponseWithCitations'
import { SourceAttribution } from '@/types/citations'

// Mock Radix tooltip to render content directly for testing
vi.mock('@radix-ui/react-tooltip', () => ({
    Provider: ({ children }: any) => <>{children}</>,
    Root: ({ children }: any) => <>{children}</>,
    Trigger: ({ children }: any) => <>{children}</>,
    Portal: ({ children }: any) => <>{children}</>,
    Content: ({ children }: any) => <div data-testid="tooltip-content">{children}</div>,
    Arrow: () => null,
}))

const sources: SourceAttribution[] = [
    {
        title: 'Biology Textbook',
        type: 'document',
        snippet: 'Mitochondria are organelles.',
        pageNumber: 3,
        documentId: 'doc-1',
        chunkIndex: 0,
    },
    {
        title: 'Cell Energy Systems',
        type: 'document',
        snippet: 'ATP is the energy currency.',
        pageNumber: 7,
        documentId: 'doc-2',
        chunkIndex: 0,
    },
    {
        title: 'Molecular Biology',
        type: 'document',
        snippet: 'Chemical energy drives processes.',
        pageNumber: 12,
        documentId: 'doc-3',
        chunkIndex: 0,
    },
]

describe('ResponseWithCitations', () => {
    it('renders plain text when no citation markers present', () => {
        render(
            <ResponseWithCitations
                response="Hello world with no citations"
                sources={sources}
            />
        )
        expect(screen.getByText('Hello world with no citations')).toBeInTheDocument()
    })

    it('renders plain text when sources array is empty', () => {
        render(
            <ResponseWithCitations
                response="Text with [1] marker but no sources"
                sources={[]}
            />
        )
        expect(screen.getByText('Text with [1] marker but no sources')).toBeInTheDocument()
    })

    it('renders source name pill for single citation', () => {
        render(
            <ResponseWithCitations
                response="The cell is important[1] for life."
                sources={sources}
            />
        )
        // Should show source title in pill (also appears in tooltip, so use getAllByText)
        const pills = screen.getAllByRole('button')
        expect(pills[0]).toHaveTextContent('Biology Textbook')
        // The surrounding text should be present
        expect(screen.getByText(/The cell is important/)).toBeInTheDocument()
        expect(screen.getByText(/for life/)).toBeInTheDocument()
    })

    it('renders grouped adjacent citations with first title + count', () => {
        render(
            <ResponseWithCitations
                response="Energy is stored[1][2] in ATP."
                sources={sources}
            />
        )
        // Adjacent [1][2] should show first title truncated to 14 + "+1" in the pill
        const pills = screen.getAllByRole('button')
        expect(pills[0]).toHaveTextContent('Biology Textb… +1')
    })

    it('renders separate name pills for non-adjacent citations', () => {
        render(
            <ResponseWithCitations
                response="Claim A[1] and claim B[2] are different."
                sources={sources}
            />
        )
        // Should have separate name pills
        const pills = screen.getAllByRole('button')
        expect(pills).toHaveLength(2)
        expect(pills[0]).toHaveTextContent('Biology Textbook')
        expect(pills[1]).toHaveTextContent('Cell Energy Syste…')
    })

    it('truncates long source titles at 18 chars with ellipsis', () => {
        const longSources: SourceAttribution[] = [
            {
                title: 'A Very Long Document Title That Exceeds The Maximum Character Limit',
                type: 'document',
                snippet: 'Some text.',
                documentId: 'doc-long',
            },
        ]
        render(
            <ResponseWithCitations
                response="Some text[1] here."
                sources={longSources}
            />
        )
        // Title should be truncated at 18 chars with ellipsis
        const pills = screen.getAllByRole('button')
        expect(pills[0]).toHaveTextContent('A Very Long Docum…')
    })

    it('cleans dirty document titles (strips hash suffix and underscores)', () => {
        const dirtySources: SourceAttribution[] = [
            {
                title: 'walnut_guide_5b75b12a',
                type: 'document',
                snippet: 'About walnuts.',
                documentId: 'doc-walnut',
            },
        ]
        render(
            <ResponseWithCitations
                response="Walnuts are good[1] for you."
                sources={dirtySources}
            />
        )
        const pills = screen.getAllByRole('button')
        expect(pills[0]).toHaveTextContent('Walnut Guide')
    })

    it('cleans and truncates grouped pill titles at 14 chars', () => {
        const groupSources: SourceAttribution[] = [
            {
                title: 'walnut_guide_5b75b12a',
                type: 'document',
                snippet: 'About walnuts.',
                documentId: 'doc-1',
            },
            {
                title: 'walnut_data_5b75b12a',
                type: 'document',
                snippet: 'Walnut data.',
                documentId: 'doc-2',
            },
        ]
        render(
            <ResponseWithCitations
                response="Facts about walnuts[1][2] are interesting."
                sources={groupSources}
            />
        )
        const pills = screen.getAllByRole('button')
        // Grouped: first title cleaned + truncated to 14 + " +1"
        expect(pills[0]).toHaveTextContent('Walnut Guide +1')
    })

    it('strips out-of-bounds citation markers from the response', () => {
        render(
            <ResponseWithCitations
                response="Only one source[1] but refs two[99]."
                sources={[sources[0]]}
            />
        )
        // [1] should render as name pill, [99] should be stripped entirely
        const pills = screen.getAllByRole('button')
        expect(pills[0]).toHaveTextContent('Biology Textbook')
        expect(screen.getByText(/but refs two\./)).toBeInTheDocument()
        expect(screen.queryByText(/\[99\]/)).not.toBeInTheDocument()
    })
})
