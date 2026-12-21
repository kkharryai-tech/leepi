import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import '@testing-library/jest-dom'
import { SourceDetailRow } from '../CitationPopover'
import { SourceAttribution } from '@/types/citations'

describe('SourceDetailRow', () => {
    it('cleans dirty document titles', () => {
        const source: SourceAttribution = {
            title: 'walnut_data_5b75b12a',
            type: 'document',
            snippet: 'Walnut nutritional data.',
            documentId: 'doc-dirty',
        }
        render(<SourceDetailRow source={source} />)
        expect(screen.getByText('Walnut Data')).toBeInTheDocument()
        expect(screen.queryByText('walnut_data_5b75b12a')).not.toBeInTheDocument()
    })

    it('renders clean titles unchanged', () => {
        const source: SourceAttribution = {
            title: 'Biology Textbook',
            type: 'document',
            snippet: 'About biology.',
            documentId: 'doc-clean',
            pageNumber: 5,
        }
        render(<SourceDetailRow source={source} />)
        expect(screen.getByText('Biology Textbook')).toBeInTheDocument()
        expect(screen.getByText('Page 5')).toBeInTheDocument()
    })
})
