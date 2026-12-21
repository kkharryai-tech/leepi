import type { Metadata } from 'next'
import { FEATURES } from '@/data/features'
import { FeatureDetailLayout } from '@/components/marketing/feature-detail-layout'

const feature = FEATURES.find(f => f.slug === 'visual-search')!

export const metadata: Metadata = {
    title: 'Visual Document Search - Find Documents by How They Look',
    description:
        'ColPali visual embeddings search documents by layout and visual content. Qdrant native MaxSim at ~400ms per query. Automatic indexing on Modal T4 GPU at upload time.',
    alternates: { canonical: '/features/visual-search' },
}

const FAQS = [
    {
        question: 'What is visual document search?',
        answer:
            'Visual document search uses the ColPali model to create embeddings from the visual layout and content of each document page, not just the extracted text. This means you can find documents by how they look — charts, diagrams, formatted tables, and complex layouts are all captured. The model produces 128-dimensional multi-vectors per page, stored in a dedicated Qdrant collection alongside your text embeddings.',
    },
    {
        question: 'How fast is visual search?',
        answer:
            'Query-time visual search runs at ~400 ms via Qdrant native MaxSim, which computes maximum similarity across all patch vectors entirely server-side in C++ with a single query call. Indexing runs at ~830 ms per page on a Modal serverless T4 GPU (warm). Cold starts take ~48 seconds but only occur after extended idle periods. Visual search results are fused with semantic and BM25 results via 3-way Reciprocal Rank Fusion.',
    },
    {
        question: 'Do I need to configure visual search?',
        answer:
            'No. When visual retrieval is enabled (the default), visual indexing runs automatically at upload time as a parallel task alongside text embedding. PDF pages are rendered at 150 DPI, low-variance patches (whitespace) are filtered out, and the top 100 patches per page are stored. No user-facing configuration is needed — it works out of the box for all PDF uploads.',
    },
]

export default function VisualSearchPage() {
    return <FeatureDetailLayout feature={feature} faqs={FAQS} />
}
