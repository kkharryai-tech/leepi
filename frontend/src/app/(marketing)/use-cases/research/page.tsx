import type { Metadata } from 'next'
import { USE_CASES } from '@/data/use-cases'
import { UseCaseDetailLayout } from '@/components/marketing/use-case-detail-layout'

const useCase = USE_CASES.find(uc => uc.slug === 'research')!

export const metadata: Metadata = {
    title: 'Research — Leepi.ai',
    description: useCase.description,
    alternates: { canonical: '/use-cases/research' },
}

const FAQS = [
    {
        question: 'What is multi-hop retrieval and when does it activate?',
        answer:
            'Multi-hop retrieval performs multiple rounds of search with query expansion and HyDE (Hypothetical Document Embeddings) to answer complex or multi-faceted research queries. The QueryRouter classifies incoming queries and routes complex, vague, or analytical questions to the multi-hop strategy automatically. Within each hop, all search queries (original, expansion, and HyDE) run concurrently via asyncio.gather for speed. Simple factual queries use a single retrieval pass.',
    },
    {
        question: 'How does the knowledge graph improve search results?',
        answer:
            'During document upload, the NER model extracts entities and the knowledge graph builds relationships between them using co-occurrence analysis with PMI (pointwise mutual information) weighting. At query time, Graph-RAG expansion uses these entity relationships to find related context that keyword or semantic search alone would miss. For example, if you query about a specific protein, the graph can surface related genes, pathways, and diseases from across your corpus. The graph uses a dual-store architecture: PostgreSQL as the source of truth and Neo4j for graph traversal queries.',
    },
    {
        question: 'How are citations tracked in RAG responses?',
        answer:
            'Every RAG response includes inline citations with source attribution. The CitationExtractor performs title normalization and numeric extraction to link response claims to specific retrieved chunks. Citations reference the document title, page number, and relevant snippet. In multi-document scenarios, the context builder groups chunks by document with clear headers, and the prompt instructs the model to attribute each claim to its source document by name.',
    },
]

export default function ResearchPage() {
    return <UseCaseDetailLayout useCase={useCase} faqs={FAQS} />
}
