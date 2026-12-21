import type { Metadata } from 'next'
import { FEATURES } from '@/data/features'
import { FeatureDetailLayout } from '@/components/marketing/feature-detail-layout'

const feature = FEATURES.find(f => f.slug === 'rag-pipeline')!

export const metadata: Metadata = {
    title: 'RAG Pipeline - Multi-Stage Retrieval with Cited Answers',
    description:
        'Production-grade retrieval pipeline with spell correction, 4 strategies, 3-way hybrid search, Cohere reranking, semantic cache, and multi-document context grouping.',
    alternates: { canonical: '/features/rag-pipeline' },
}

const FAQS = [
    {
        question: 'How does the retrieval pipeline work?',
        answer:
            'Every query passes through a multi-stage pipeline: spell correction (~10 ms, pyspellchecker with 120K-word dictionary), query rewriting (resolves pronouns via conversation history), strategy routing (selects from 4 retrieval strategies based on complexity), 3-way hybrid search (semantic embeddings + BM25 full-text + ColPali visual), Cohere reranking with Cross-Encoder fallback, and a semantic cache with 0.95 similarity threshold and 24-hour TTL for instant repeat-query responses.',
    },
    {
        question: 'What retrieval strategies are available?',
        answer:
            'Four strategies adapt to query complexity. Simple performs a single-pass semantic search for straightforward lookups. Multi-hop uses iterative query expansion with HyDE (hypothetical document embeddings) for nuanced questions. Iterative progressively refines results across multiple rounds. Sub-question decomposes complex queries into independent sub-parts, retrieves for each, then synthesizes a unified answer. The QueryRouter selects the best strategy automatically.',
    },
    {
        question: 'Does Leepi.ai support multi-document queries?',
        answer:
            'Yes. When a query spans multiple documents, the context builder groups retrieved chunks by document and inserts clear document headers between groups. A per-document token cap (default 70%) prevents any single source from dominating the context window. The LLM prompt includes explicit instructions to attribute values by document name and flag conflicts when sources disagree.',
    },
]

export default function RagPipelinePage() {
    return <FeatureDetailLayout feature={feature} faqs={FAQS} />
}
