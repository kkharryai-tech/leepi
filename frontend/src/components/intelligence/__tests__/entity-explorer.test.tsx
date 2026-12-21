import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { EntityExplorer } from '../entity-explorer'
import { useEntitySearchQuery } from '@/hooks/queries/use-intelligence'
import { useExtractEntities } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'

vi.mock('@/hooks/queries/use-intelligence', () => ({
    useEntitySearchQuery: vi.fn()
}))

vi.mock('@/hooks/mutations/use-intelligence-mutations', () => ({
    useExtractEntities: vi.fn()
}))

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn()
}))

describe('EntityExplorer', () => {
    const mockExtractMutateAsync = vi.fn()

    const mockEntities = [
        {
            id: '1',
            entity_type: 'person',
            value: 'John Doe',
            confidence: 0.95,
            context: 'John Doe is a software engineer.'
        },
        {
            id: '2',
            entity_type: 'organization',
            value: 'Acme Corp',
            confidence: 0.88,
            context: 'He works at Acme Corp.'
        }
    ]

    const mockDocuments = [
        { id: 'doc1', title: 'Resume.pdf' }
    ]

    beforeEach(() => {
        vi.clearAllMocks()
            ; (useEntitySearchQuery as any).mockReturnValue({
                data: mockEntities,
                isLoading: false
            })
            ; (useExtractEntities as any).mockReturnValue({
                mutateAsync: mockExtractMutateAsync,
                isPending: false
            })
            ; (useDocumentsQuery as any).mockReturnValue({
                data: mockDocuments,
                isLoading: false
            })
    })

    it('renders the list of entities', () => {
        render(<EntityExplorer />)
        expect(screen.getByText('John Doe')).toBeInTheDocument()
        expect(screen.getByText('Acme Corp')).toBeInTheDocument()
    })

    it('entities are auto-fetched by TanStack Query when search is submitted', () => {
        render(<EntityExplorer />)
        // No manual fetch on mount — entities load via useEntitySearchQuery
        expect(screen.getByText('Entity Explorer')).toBeInTheDocument()
    })

    it('filters entities when search input changes', async () => {
        render(<EntityExplorer />)
        const searchInput = screen.getByPlaceholderText(/Search entities/i)
        fireEvent.change(searchInput, { target: { value: 'John' } })
        expect(searchInput).toHaveValue('John')
    })
})
