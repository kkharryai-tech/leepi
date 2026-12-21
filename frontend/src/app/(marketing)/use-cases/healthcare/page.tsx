import type { Metadata } from 'next'
import { USE_CASES } from '@/data/use-cases'
import { UseCaseDetailLayout } from '@/components/marketing/use-case-detail-layout'

const useCase = USE_CASES.find(uc => uc.slug === 'healthcare')!

export const metadata: Metadata = {
    title: 'Healthcare — Leepi.ai',
    description: useCase.description,
    alternates: { canonical: '/use-cases/healthcare' },
}

const FAQS = [
    {
        question: 'What medical entities does Leepi.ai recognize?',
        answer:
            'The universal NER model covers 200 entity types across 18 domains, including drug names (metformin, lisinopril), diseases (diabetes mellitus, hypertension), lab tests (HbA1c, creatinine), anatomy terms, clinical abbreviations, procedures, and pharma entities. The model is a single custom-trained spaCy pipeline that replaces three separate models — running at 70 MB instead of 430 MB.',
    },
    {
        question: 'How does medical spell correction work?',
        answer:
            'The query spell corrector uses pyspellchecker with a curated dictionary of 1,830 medical terms including drug names, diseases, lab tests, anatomy, abbreviations, and procedures. These terms are protected from being "corrected" to non-medical words during query processing. For example, "metformin" and "hba1c" are preserved exactly as typed. Medical terms are loaded when RAG_SPELL_CORRECTOR_MEDICAL_TERMS is enabled.',
    },
    {
        question: 'Is Leepi.ai HIPAA-compliant?',
        answer:
            'Leepi.ai enforces multi-tenant data isolation at the organization level — every document, query, and entity is scoped to your organization with no cross-tenant data access. The platform uses encrypted connections (TLS), httpOnly JWT cookies, and per-account brute force protection. However, HIPAA compliance requires a Business Associate Agreement and additional infrastructure controls. Contact us to discuss your specific compliance requirements.',
    },
]

export default function HealthcarePage() {
    return <UseCaseDetailLayout useCase={useCase} faqs={FAQS} />
}
