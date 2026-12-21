import type { Metadata } from 'next'
import { USE_CASES } from '@/data/use-cases'
import { UseCaseDetailLayout } from '@/components/marketing/use-case-detail-layout'

const useCase = USE_CASES.find(uc => uc.slug === 'legal')!

export const metadata: Metadata = {
    title: 'Legal — Leepi.ai',
    description: useCase.description,
    alternates: { canonical: '/use-cases/legal' },
}

const FAQS = [
    {
        question: 'How does Leepi.ai handle contract tables and schedules?',
        answer:
            'The table-preserving chunking system converts tables into row-linearized key-value format (Header: Value per line) so column semantics survive chunking. Each row becomes a "Row N" block with header-value pairs. Tables are never split mid-row, and each table chunk is tagged with chunk_type="table" for precise retrieval. Parallel pdfplumber extraction also catches borderless tables that line-based detection misses.',
    },
    {
        question: 'What legal entity types does the NER model recognize?',
        answer:
            'The universal NER model recognizes COURT, STATUTE, CASE_NUMBER, LEGAL_TERM, JURISDICTION, CONTRACT_CLAUSE, REGULATION, and COMPLIANCE_STANDARD entity types as part of its 200 entity types across 18 domains. These entities are extracted automatically during document upload and stored as searchable metadata for knowledge graph relationships and query expansion.',
    },
    {
        question: 'Can I compare two versions of a contract?',
        answer:
            'Yes. The Comparison Analysis Studio template accepts two or more documents and produces a structured diff highlighting key differences. The platform also includes a semantic diff engine that uses embeddings to identify meaningful content changes beyond simple text differences, so rephrasings and structural reorganizations are detected alongside substantive edits.',
    },
]

export default function LegalPage() {
    return <UseCaseDetailLayout useCase={useCase} faqs={FAQS} />
}
