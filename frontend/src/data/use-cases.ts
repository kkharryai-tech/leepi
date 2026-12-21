/**
 * Use case data — real capabilities mapped to verticals.
 * Not customer testimonials — capability descriptions from the actual codebase.
 */

export interface UseCase {
  slug: string
  name: string
  tagline: string
  description: string
  icon: 'stethoscope' | 'scale' | 'trending-up' | 'graduation-cap' | 'microscope'
  capabilities: { title: string; detail: string }[]
  relevantTemplates: string[]
}

export const USE_CASES: UseCase[] = [
  {
    slug: 'healthcare',
    name: 'Healthcare',
    tagline: 'Understands medical terminology out of the box',
    icon: 'stethoscope',
    description:
      'Search clinical documents, drug references, and patient records with AI that recognizes medical terms automatically.',
    capabilities: [
      {
        title: 'Medical-Aware Search',
        detail:
          'Recognizes drug names, diseases, lab tests, anatomy terms, and clinical abbreviations — no setup required.',
      },
      {
        title: 'Scanned Record Support',
        detail:
          'OCR processes scanned medical records, including handwritten notes and poor-quality scans.',
      },
      {
        title: 'Medical Reference Packs',
        detail:
          'SNOMED CT, RxNorm, and LOINC terminology packs available to enrich your document analysis.',
      },
      {
        title: 'Complete Data Isolation',
        detail:
          'Organization-level isolation. Your data is never mixed with other accounts.',
      },
    ],
    relevantTemplates: ['Document Summary', 'Data Extractor', 'FAQ Generator'],
  },
  {
    slug: 'legal',
    name: 'Legal',
    tagline: 'Find any clause across thousands of contracts',
    icon: 'scale',
    description:
      'Analyze contracts and legal documents. Tables, clauses, and terms stay structured and searchable.',
    capabilities: [
      {
        title: 'Contract Analysis',
        detail:
          'Extract key terms, obligations, risks, and renewal dates from contracts automatically.',
      },
      {
        title: 'Table & Clause Preservation',
        detail:
          'Payment schedules, SLA terms, and fee structures remain intact — never broken apart.',
      },
      {
        title: 'Version Comparison',
        detail:
          'Compare document versions to spot meaningful changes, not just text diffs.',
      },
      {
        title: 'Client-Ready Exports',
        detail:
          'Generate PDF reports or PowerPoint presentations from your analysis.',
      },
    ],
    relevantTemplates: ['Contract Reviewer', 'Comparison Analysis', 'Executive Brief'],
  },
  {
    slug: 'finance',
    name: 'Finance',
    tagline: 'Extract data from financial PDFs accurately',
    icon: 'trending-up',
    description:
      'Process tax forms, annual reports, and statements. Tables and figures are extracted correctly, even borderless ones.',
    capabilities: [
      {
        title: 'Accurate Table Extraction',
        detail:
          'Handles borderless financial tables that other tools miss — critical for tax forms and statements.',
      },
      {
        title: 'Multi-Document Integrity',
        detail:
          'Cross-reference multiple documents without blending values. Conflicts between sources are flagged.',
      },
      {
        title: 'Financial Term Recognition',
        detail:
          'Automatically identifies currencies, tickers, metrics, and fiscal periods in your documents.',
      },
      {
        title: 'Structured Output',
        detail:
          'Generate comparison tables, metrics dashboards, and charts from financial data.',
      },
    ],
    relevantTemplates: ['Data Extractor', 'Comparison Analysis', 'Executive Brief'],
  },
  {
    slug: 'education',
    name: 'Education',
    tagline: 'Turn any learning material into study tools',
    icon: 'graduation-cap',
    description:
      'Upload textbooks, lectures, or slides. Get flashcards, quizzes, and study guides instantly.',
    capabilities: [
      {
        title: 'Flashcard & Quiz Generation',
        detail:
          'Auto-generate flashcards with difficulty levels and quizzes with answer explanations from your material.',
      },
      {
        title: 'Lecture Transcription',
        detail:
          'Upload audio or video recordings and get searchable transcripts automatically.',
      },
      {
        title: 'Study Guide Builder',
        detail:
          'Structured study guides with key concepts, definitions, and summaries organized by topic.',
      },
      {
        title: 'Any Format Welcome',
        detail:
          'PDFs, slides, audio recordings, video lectures — all become searchable knowledge.',
      },
    ],
    relevantTemplates: ['Flashcard Generator', 'Quiz Generator', 'Study Guide'],
  },
  {
    slug: 'research',
    name: 'Research',
    tagline: 'Ask complex questions across your entire corpus',
    icon: 'microscope',
    description:
      'Analyze papers and reports with multi-step reasoning. Every answer is cited back to the source.',
    capabilities: [
      {
        title: 'Deep Multi-Step Queries',
        detail:
          'Complex questions are broken down and answered across multiple documents automatically.',
      },
      {
        title: 'Automatic Relationship Mapping',
        detail:
          'Discovers connections between concepts, people, and findings across your research library.',
      },
      {
        title: 'Source-Cited Answers',
        detail:
          'Every response includes inline citations linking to specific documents and pages.',
      },
      {
        title: 'Conflict Detection',
        detail:
          'When sources disagree, discrepancies are flagged and attributed to each document.',
      },
    ],
    relevantTemplates: ['Executive Brief', 'Document Summary', 'FAQ Generator'],
  },
]
