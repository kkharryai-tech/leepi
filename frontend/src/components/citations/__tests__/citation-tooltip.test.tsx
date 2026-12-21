import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import '@testing-library/jest-dom'
import { SourceAttribution } from '@/types/citations'

// Mock Radix Tooltip to render content directly (jsdom doesn't support pointer events for portals)
vi.mock('@radix-ui/react-tooltip', () => ({
    Provider: ({ children }: any) => <>{children}</>,
    Root: ({ children }: any) => <>{children}</>,
    Trigger: ({ children }: any) => <>{children}</>,
    Portal: ({ children }: any) => <>{children}</>,
    Content: ({ children }: any) => <div data-testid="tooltip-content">{children}</div>,
    Arrow: () => null,
}))

// Import after mock
import { CitationTooltip } from '../CitationTooltip'

const docSource: SourceAttribution = {
    title: 'Biology Textbook Ch.3',
    type: 'document',
    snippet: 'Mitochondria are membrane-bound organelles found in the cytoplasm.',
    pageNumber: 3,
    documentId: 'doc-1',
    chunkIndex: 0,
}

const webSource: SourceAttribution = {
    title: 'Wikipedia - Mitochondria',
    type: 'web',
    snippet: 'The mitochondrion is a double-membrane-bound organelle.',
    url: 'https://en.wikipedia.org/wiki/Mitochondrion',
    documentId: 'web-1',
    chunkIndex: 0,
}

describe('CitationTooltip', () => {
    it('renders trigger children', () => {
        render(
            <CitationTooltip sources={[docSource]}>
                <span data-testid="trigger">1</span>
            </CitationTooltip>
        )
        expect(screen.getByTestId('trigger')).toBeInTheDocument()
    })

    it('shows source title in tooltip content', () => {
        render(
            <CitationTooltip sources={[docSource]}>
                <span>1</span>
            </CitationTooltip>
        )
        expect(screen.getByText('Biology Textbook Ch.3')).toBeInTheDocument()
    })

    it('shows snippet text in tooltip content', () => {
        render(
            <CitationTooltip sources={[docSource]}>
                <span>1</span>
            </CitationTooltip>
        )
        expect(screen.getByText(/Mitochondria are membrane-bound/)).toBeInTheDocument()
    })

    it('shows page number for document sources', () => {
        render(
            <CitationTooltip sources={[docSource]}>
                <span>1</span>
            </CitationTooltip>
        )
        expect(screen.getByText('Page 3')).toBeInTheDocument()
    })

    it('shows domain for web sources', () => {
        render(
            <CitationTooltip sources={[webSource]}>
                <span>1</span>
            </CitationTooltip>
        )
        expect(screen.getByText('en.wikipedia.org')).toBeInTheDocument()
    })

    it('renders multiple sources', () => {
        render(
            <CitationTooltip sources={[docSource, webSource]}>
                <span>1,2</span>
            </CitationTooltip>
        )
        expect(screen.getByText('Biology Textbook Ch.3')).toBeInTheDocument()
        expect(screen.getByText('Wikipedia - Mitochondria')).toBeInTheDocument()
    })

    it('cleans dirty document titles in tooltip content', () => {
        const dirtySource: SourceAttribution = {
            title: 'walnut_data_5b75b12a',
            type: 'document',
            snippet: 'Walnut nutritional data.',
            documentId: 'doc-dirty',
            chunkIndex: 0,
        }
        render(
            <CitationTooltip sources={[dirtySource]}>
                <span>1</span>
            </CitationTooltip>
        )
        expect(screen.getByText('Walnut Data')).toBeInTheDocument()
        expect(screen.queryByText('walnut_data_5b75b12a')).not.toBeInTheDocument()
    })

    it('renders children directly when sources array is empty', () => {
        render(
            <CitationTooltip sources={[]}>
                <span data-testid="trigger">1</span>
            </CitationTooltip>
        )
        expect(screen.getByTestId('trigger')).toBeInTheDocument()
        expect(screen.queryByTestId('tooltip-content')).not.toBeInTheDocument()
    })
})
