/**
 * Workflow template data — real templates from the platform.
 * These are the 12 curated frontend templates available in Studio.
 */

export interface WorkflowTemplate {
  slug: string
  name: string
  description: string
  category: string
  outputTypes: string[]
}

export const WORKFLOW_TEMPLATES: WorkflowTemplate[] = [
  {
    slug: 'flashcard-generator',
    name: 'Flashcard Generator',
    description: 'Generate study flashcards with questions, answers, and difficulty levels from any document.',
    category: 'Education',
    outputTypes: ['flashcard'],
  },
  {
    slug: 'document-summary',
    name: 'Document Summary',
    description: 'Generate comprehensive summaries of uploaded documents with key takeaways and structured highlights.',
    category: 'Analysis',
    outputTypes: ['text', 'key_value', 'list'],
  },
  {
    slug: 'data-extractor',
    name: 'Data Extractor',
    description: 'Extract structured data from documents into tables, key-value pairs, and metrics.',
    category: 'Extraction',
    outputTypes: ['table', 'key_value', 'metric'],
  },
  {
    slug: 'presentation-generator',
    name: 'Presentation Generator',
    description: 'Create presentation-ready content with headers, bullet points, and visual sections from your documents.',
    category: 'Generation',
    outputTypes: ['header', 'text', 'list', 'chart_bar'],
  },
  {
    slug: 'comparison-analysis',
    name: 'Comparison Analysis',
    description: 'Compare multiple documents side-by-side, highlighting differences, similarities, and conflicts.',
    category: 'Analysis',
    outputTypes: ['table', 'text', 'alert', 'metric'],
  },
  {
    slug: 'meeting-notes',
    name: 'Meeting Notes',
    description: 'Extract action items, decisions, and key discussion points from meeting transcripts or recordings.',
    category: 'Extraction',
    outputTypes: ['checklist', 'text', 'timeline'],
  },
  {
    slug: 'executive-brief',
    name: 'Executive Brief',
    description: 'Produce concise executive summaries with key findings, recommendations, and data visualizations.',
    category: 'Analysis',
    outputTypes: ['header', 'text', 'metric', 'chart_pie'],
  },
  {
    slug: 'contract-reviewer',
    name: 'Contract Reviewer',
    description: 'Analyze contracts for key terms, obligations, risks, renewal dates, and financial commitments.',
    category: 'Legal',
    outputTypes: ['table', 'alert', 'checklist', 'key_value'],
  },
  {
    slug: 'study-guide',
    name: 'Study Guide',
    description: 'Create structured study guides with key concepts, definitions, and topic summaries from educational materials.',
    category: 'Education',
    outputTypes: ['header', 'text', 'key_value', 'list'],
  },
  {
    slug: 'quiz-generator',
    name: 'Quiz Generator',
    description: 'Create multiple-choice quizzes with answer explanations grounded in your source material.',
    category: 'Education',
    outputTypes: ['quiz'],
  },
  {
    slug: 'resume-analyzer',
    name: 'Resume Analyzer',
    description: 'Analyze resumes and CVs to extract skills, experience, education, and generate structured profiles.',
    category: 'Extraction',
    outputTypes: ['key_value', 'table', 'list', 'metric'],
  },
  {
    slug: 'faq-generator',
    name: 'FAQ Generator',
    description: 'Automatically generate frequently asked questions and answers from your document collection.',
    category: 'Generation',
    outputTypes: ['text', 'key_value'],
  },
]
