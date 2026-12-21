/**
 * Feature data — real capabilities from the codebase.
 * Used by features overview page, landing page, and feature detail pages.
 */

export interface Feature {
  slug: string
  name: string
  tagline: string
  description: string
  highlights: string[]
  icon: 'search' | 'layers' | 'sparkles' | 'network' | 'eye' | 'plug'
  isNew?: boolean
}

export const FEATURES: Feature[] = [
  {
    slug: 'rag-pipeline',
    name: 'RAG Pipeline',
    tagline: 'Ask questions, get cited answers from your documents',
    description:
      'Turn your documents into a searchable knowledge base. Every answer includes citations back to the source.',
    highlights: [
      'Cited answers grounded in your documents — no hallucinated claims',
      'Handles typos, follow-up questions, and complex multi-part queries',
      'Searches across all your documents simultaneously',
      'Caches repeated questions for instant responses',
    ],
    icon: 'search',
  },
  {
    slug: 'multimodal',
    name: 'Multimodal Processing',
    tagline: 'Upload anything — PDFs, images, audio, video',
    description:
      'Drop in any file and start asking questions. Leepi handles the rest.',
    highlights: [
      'PDFs including scanned documents and complex tables',
      'Images, Word, Excel, and PowerPoint files',
      'Audio and video files transcribed automatically',
      'Tables preserved with full structure intact',
    ],
    icon: 'layers',
  },
  {
    slug: 'studio',
    name: 'Studio',
    tagline: 'Describe what you need in plain English',
    description:
      'Generate summaries, flashcards, quizzes, charts, and reports from your documents — just describe what you want.',
    highlights: [
      '12 ready-made templates for common tasks',
      'Tables, charts, flashcards, quizzes, and more',
      'Export to PDF, CSV, PowerPoint, or share via link',
      '3 free tools: PDF-to-Text, Image-to-Text, Audio-to-Text',
    ],
    icon: 'sparkles',
  },
  {
    slug: 'knowledge-graph',
    name: 'Knowledge Graph',
    tagline: 'See how your documents connect',
    description:
      'Automatically maps people, places, concepts, and their relationships across your entire document library.',
    highlights: [
      'Recognizes entities across 18 domains — medical, legal, financial, and more',
      'Surfaces hidden connections between documents',
      'Powers smarter search by understanding context',
      'Builds automatically as you upload',
    ],
    icon: 'network',
  },
  {
    slug: 'visual-search',
    name: 'Visual Document Search',
    tagline: 'Find documents by what they look like',
    description:
      'Search by layout, charts, and figures — not just text. Perfect for diagrams, infographics, and formatted reports.',
    highlights: [
      'Finds charts, diagrams, and visual content that text search misses',
      'Combined with text search for the most relevant results',
      'Works automatically on every uploaded document',
      'Ideal for slide decks, reports, and technical drawings',
    ],
    icon: 'eye',
    isNew: true,
  },
  {
    slug: 'connectors',
    name: 'Connectors',
    tagline: 'Import from Google Drive, Notion, and Slack',
    description:
      'Bring in documents from the tools you already use. One click to connect, automatic sync.',
    highlights: [
      'Google Drive: browse and import files directly',
      'Notion: import pages and databases',
      'Slack: capture messages and threads as knowledge',
      'Secure OAuth — tokens encrypted, auto-refreshed',
    ],
    icon: 'plug',
    isNew: true,
  },
]
