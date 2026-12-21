import type { Metadata } from 'next'
import { FEATURES } from '@/data/features'
import { FeatureDetailLayout } from '@/components/marketing/feature-detail-layout'

const feature = FEATURES.find(f => f.slug === 'knowledge-graph')!

export const metadata: Metadata = {
    title: 'Knowledge Graph - Automatic Entity Extraction and Relationship Mapping',
    description:
        'Automatic entity extraction with 200 NER types across 18 domains, 3-tier entity resolution, co-occurrence edges with PMI weighting, and Graph-RAG query expansion.',
    alternates: { canonical: '/features/knowledge-graph' },
}

const FAQS = [
    {
        question: 'How are entities extracted?',
        answer:
            'Leepi.ai uses a universal NER model with 200 entity types across 18 domains including medical, legal, financial, tech, science, geography, and more. The model is a single custom-trained spaCy pipeline with a hybrid architecture: an EntityRuler with 1,900+ gazetteer patterns and 8 regex rules runs before a trained NER component built on en_core_web_lg with 560K word vectors. It runs at ~70 MB instead of the 430 MB required by the three separate models it replaced.',
    },
    {
        question: 'What is entity resolution?',
        answer:
            'Entity resolution merges different mentions of the same real-world entity. Leepi.ai uses a 3-tier chain: exact string match first, then fuzzy matching via RapidFuzz (Levenshtein distance) for near-matches like typos, and finally embedding similarity using OpenAI embeddings for semantically equivalent names. This ensures "IBM", "International Business Machines", and "I.B.M." all resolve to the same entity node in the graph.',
    },
    {
        question: 'How does Graph-RAG work?',
        answer:
            'When Graph-RAG is enabled, entity relationships in the knowledge graph expand search queries to find related context that keyword search alone would miss. For example, if a document mentions a drug name, the graph can surface related entities like its manufacturer, known side effects, or regulatory approvals from other documents. Co-occurrence edges are weighted using PMI (pointwise mutual information) to rank relationship strength.',
    },
]

export default function KnowledgeGraphPage() {
    return <FeatureDetailLayout feature={feature} faqs={FAQS} />
}
