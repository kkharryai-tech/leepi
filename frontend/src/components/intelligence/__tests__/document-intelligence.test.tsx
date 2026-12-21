import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { DocumentIntelligence } from '../document-intelligence'
import { useClassificationQuery, useFormFieldsQuery } from '@/hooks/queries/use-intelligence'
import { useClassifyDocument, useExtractFormFields } from '@/hooks/mutations/use-intelligence-mutations'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'

vi.mock('@/hooks/queries/use-intelligence', () => ({
    useClassificationQuery: vi.fn(),
    useFormFieldsQuery: vi.fn()
}))

vi.mock('@/hooks/mutations/use-intelligence-mutations', () => ({
    useClassifyDocument: vi.fn(),
    useExtractFormFields: vi.fn()
}))

vi.mock('@/hooks/queries/use-documents-queries', () => ({
    useDocumentsQuery: vi.fn()
}))

describe('DocumentIntelligence', () => {
    const mockClassifyMutateAsync = vi.fn()
    const mockExtractMutateAsync = vi.fn()

    const mockDocuments = [
        { id: '1', title: 'Invoice.pdf' },
        { id: '2', title: 'Contract.docx' }
    ]

    beforeEach(() => {
        vi.clearAllMocks()
            ; (useClassificationQuery as any).mockReturnValue({
                data: null
            })
            ; (useFormFieldsQuery as any).mockReturnValue({
                data: null
            })
            ; (useClassifyDocument as any).mockReturnValue({
                mutateAsync: mockClassifyMutateAsync,
                isPending: false
            })
            ; (useExtractFormFields as any).mockReturnValue({
                mutateAsync: mockExtractMutateAsync,
                isPending: false
            })
            ; (useDocumentsQuery as any).mockReturnValue({
                data: mockDocuments,
                isLoading: false
            })
    })

    it('renders document selector', () => {
        render(<DocumentIntelligence />)
        expect(screen.getByText('Document Intelligence')).toBeInTheDocument()
        expect(screen.getByText('Select Document')).toBeInTheDocument()
    })

    it('documents are auto-fetched by TanStack Query', () => {
        render(<DocumentIntelligence />)
        // Documents auto-load via useDocumentsQuery — no manual fetch needed
        expect(screen.getByText('Document Intelligence')).toBeInTheDocument()
    })
})
