/**
 * Type definitions and template workflows for the workflow system.
 *
 * Provides pre-built workflow templates that match the backend JSON schema.
 */

/**
 * Strip auto-generated hash suffixes from workflow names and convert to Title Case.
 * Backend auto-save appends `_<8-hex-chars>` on name collision (e.g. "my_workflow_b039181c").
 * This function removes that suffix before display.
 */
export function cleanDisplayName(name: string): string {
    // Strip trailing _<8 hex chars> suffix (auto-save collision avoidance)
    const stripped = name.replace(/_[0-9a-f]{8}$/i, '')
    return stripped
        .replace(/_/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase())
}

export const AGENT_TYPES = [
    'classifier',
    'extractor',
    'retriever',
    'checklist',
    'cross_referencer',
    'generator',
] as const

export type AgentType = (typeof AGENT_TYPES)[number]

/** Workflow definition matching the backend JSON schema. */
export interface WorkflowDefinition {
    name: string
    vertical: string
    description: string
    steps: WorkflowStep[]
    rag_config?: RagConfig
    reference_packs?: string[]
    output_schema?: string
}

export interface WorkflowStep {
    agent: AgentType
    name: string
    config: Record<string, unknown>
    optional?: boolean
    transitions?: WorkflowTransition[]
}

export interface WorkflowTransition {
    when?: string
    goto?: string
    default?: string
}

export interface RagConfig {
    enabled: boolean
    top_k: number
    rerank: boolean
    min_score: number
    context_max_tokens: number
}

export interface WorkflowTemplate {
    id: string
    name: string
    displayName: string
    vertical: string
    description: string
    category: string
    popular?: boolean
    /** Lucide icon name — overrides category default when set. */
    icon?: string
    /** Curated prompt sent to generateAndRun — hidden from user, drives the intelligence pipeline. */
    prompt: string
    /** Optional workflow definition — only used for "Edit in Canvas" (not in the run path). */
    definition?: WorkflowDefinition
}

/** Pre-built templates for the landing page — ordered by broad appeal based on market research. */
export const WORKFLOW_TEMPLATES: WorkflowTemplate[] = [
    {
        id: 'document_summary',
        name: 'document_summary',
        displayName: 'Document Summary',
        vertical: 'general',
        description: 'Summarize key findings, themes, and takeaways from your sources',
        category: 'custom',
        icon: 'file-text',
        popular: true,
        prompt: 'Summarize my sources comprehensively. Extract the key findings, main themes, important data points, and critical takeaways. Organize the summary by topic with a brief executive overview at the top and detailed sections below.',
    },
    {
        id: 'data_extractor',
        name: 'data_extractor',
        displayName: 'Data Extractor',
        vertical: 'general',
        description: 'Extract structured data — names, dates, figures, and key fields',
        category: 'custom',
        icon: 'table-properties',
        popular: true,
        prompt: 'Extract all structured data from my sources. Pull out names, dates, numbers, amounts, addresses, and any key fields. Present the extracted data in organized tables with clear headers. Include a summary of what was found and any data that may need verification.',
    },
    {
        id: 'presentation_generator',
        name: 'presentation_generator',
        displayName: 'Presentation Generator',
        vertical: 'general',
        description: 'Turn your sources into a professional slide deck',
        category: 'custom',
        icon: 'presentation',
        popular: true,
        prompt: 'Create a professional slide deck presentation from my sources. Include a title slide, executive summary, key findings with data highlights, supporting evidence, and a conclusions slide. Use charts and metrics where the data supports it.',
    },
    {
        id: 'comparison_analysis',
        name: 'comparison_analysis',
        displayName: 'Comparison Analysis',
        vertical: 'research',
        description: 'Compare and contrast key themes across your sources',
        category: 'research',
        icon: 'git-compare-arrows',
        prompt: 'Compare and contrast the key themes, arguments, and data across all my sources. Identify areas of agreement and disagreement, highlight unique contributions from each source, and produce a structured comparison matrix with a summary of findings.',
    },
    {
        id: 'meeting_notes',
        name: 'meeting_notes',
        displayName: 'Meeting Notes',
        vertical: 'general',
        description: 'Extract action items, decisions, and key discussion points',
        category: 'custom',
        icon: 'clipboard-list',
        prompt: 'Extract structured meeting notes from my sources. Identify action items with owners and deadlines, key decisions made, discussion topics and outcomes, follow-up items, and attendee contributions. Present as an organized meeting summary with a checklist of action items.',
    },
    {
        id: 'executive_brief',
        name: 'executive_brief',
        displayName: 'Executive Brief',
        vertical: 'general',
        description: 'Generate a concise executive summary with recommendations',
        category: 'custom',
        icon: 'briefcase',
        prompt: 'Create an executive summary report from my sources. Include key findings, critical metrics, risk factors, recommendations, and action items. Keep it concise and decision-oriented with clear takeaways for leadership.',
    },
    {
        id: 'contract_reviewer',
        name: 'contract_reviewer',
        displayName: 'Contract Reviewer',
        vertical: 'legal',
        description: 'Review contracts for key terms, obligations, and risk areas',
        category: 'legal',
        icon: 'scale',
        prompt: 'Review the contract in my sources. Extract key terms, parties involved, obligations, deadlines, payment terms, termination clauses, liability provisions, and any unusual or risky clauses. Produce a structured risk assessment with a checklist of items that need attention.',
    },
    {
        id: 'study_guide',
        name: 'study_guide',
        displayName: 'Study Guide',
        vertical: 'student',
        description: 'Turn lecture notes or textbooks into organized study summaries',
        category: 'student',
        icon: 'graduation-cap',
        prompt: 'Create comprehensive study materials from my sources. Generate a structured study summary organized by topic with the most important concepts highlighted, key definitions, and a quick-review section for exam preparation.',
    },
    {
        id: 'flashcard_generator',
        name: 'flashcard_generator',
        displayName: 'Flashcard Generator',
        vertical: 'student',
        description: 'Extract key concepts and generate Q&A flashcards',
        category: 'student',
        icon: 'layers',
        prompt: 'Extract the most important concepts, terms, and facts from my sources. Generate flashcards in front/back Q&A format, organized by topic. Include difficulty levels (easy, medium, hard) and cover all key material.',
    },
    {
        id: 'quiz_generator',
        name: 'quiz_generator',
        displayName: 'Quiz Generator',
        vertical: 'student',
        description: 'Generate quiz questions from study material with answer keys',
        category: 'student',
        icon: 'circle-help',
        prompt: 'Generate multiple-choice quiz questions from my sources. Each question should have 4 options with one correct answer, an explanation of why the answer is correct, and a difficulty rating. Cover all major topics evenly.',
    },
    {
        id: 'resume_analyzer',
        name: 'resume_analyzer',
        displayName: 'Resume Analyzer',
        vertical: 'general',
        description: 'Analyze resumes for skills, experience, strengths, and gaps',
        category: 'custom',
        icon: 'user-check',
        prompt: 'Analyze the resume in my sources. Extract skills, work experience, education, certifications, and achievements. Assess strengths and potential gaps, suggest improvements, and provide an overall profile summary with key highlights.',
    },
    {
        id: 'faq_generator',
        name: 'faq_generator',
        displayName: 'FAQ Generator',
        vertical: 'general',
        description: 'Generate a comprehensive FAQ document from your sources',
        category: 'custom',
        icon: 'help-circle',
        prompt: 'Generate a comprehensive FAQ document from my sources. Identify the most likely questions a reader would have, organize them by topic, and provide clear concise answers with references to the source material where applicable.',
    },
]

/** Workflows hidden from the catalog — too niche, failing quality tests, or promoted to frontend templates. */
export const HIDDEN_WORKFLOWS = new Set([
    'diagnosis_coder',
    'discharge_planner',
    'medication_review',
    'title_search',
    'closing_checklist',
    'lease_analyzer',
    'property_appraisal',
    'methodology_reviewer',
    'grant_analyzer',
    'resume_analyzer',  // promoted to frontend template
    'tax_prep',
    'lab_interpreter',
    'order_reconciler',
    'patent_analyzer',
    'contract_review',
    'literature_review',
    'essay_outliner',
    'citation_formatter',
    'receipt_organizer',
    'data_extraction',
    'patient_summary',  // replaced by broader Document Summary
    'invoice_processor', // replaced by broader Data Extractor
    'budget_planner',    // replaced by broader Data Extractor
])

/** Catalog tab type. */
export type CatalogTab = 'agents' | 'nanoApps'

/** NanoApp type definition — interactive micro-application from documents. */
export interface NanoAppType {
    id: string
    name: string
    description: string
    icon: string
    /** Curated prompt that drives the LangGraph workflow. */
    prompt: string
}

/** Curated nanoApp types — replaces old template cards. */
export const NANO_APP_TYPES: NanoAppType[] = [
    { id: 'kanban', name: 'Kanban Board', description: 'Task management with columns', icon: 'columns-3', prompt: 'Create a Kanban board with task columns (Backlog, In Progress, Review, Done). Extract all tasks, assignees, priorities, and due dates from my sources.' },
    { id: 'bug_tracker', name: 'Bug Tracker', description: 'Issue tracking with severity', icon: 'bug', prompt: 'Create a bug tracker table. Extract all bugs, issues, or defects with ID, title, severity, status, assignee, and component from my sources.' },
    { id: 'checklist', name: 'Checklist', description: 'Interactive to-do list', icon: 'list-checks', prompt: 'Create an interactive checklist from my sources. Extract all action items, tasks, requirements, or obligations as checkable items.' },
    { id: 'expense_tracker', name: 'Expense Tracker', description: 'Budget & spending', icon: 'wallet', prompt: 'Create an expense tracker from my sources. Extract all financial items, amounts, categories, and dates into an editable table with totals.' },
    { id: 'study_planner', name: 'Study Planner', description: 'Exam prep schedule', icon: 'calendar-clock', prompt: 'Create a study planner from my sources. Extract topics and organize into a weekly schedule with milestones.' },
    { id: 'data_table', name: 'Data Table', description: 'Editable structured data', icon: 'table-properties', prompt: 'Extract all structured data from my sources into an editable table with organized columns for names, dates, numbers, and key fields.' },
    { id: 'summary', name: 'Summary Report', description: 'Key findings & insights', icon: 'file-text', prompt: 'Summarize my sources comprehensively. Extract key findings, main themes, important data points, and critical takeaways.' },
    { id: 'comparison', name: 'Comparison', description: 'Compare across sources', icon: 'git-compare-arrows', prompt: 'Compare and contrast the key themes, arguments, and data across all my sources. Identify agreements, disagreements, and unique insights.' },
    { id: 'contract_review', name: 'Contract Review', description: 'Terms & obligations', icon: 'scale', prompt: 'Review the contract in my sources. Extract key terms, parties, obligations, deadlines, payment terms, and flag any risks or unusual clauses.' },
    { id: 'meeting_notes', name: 'Meeting Notes', description: 'Action items & decisions', icon: 'clipboard-list', prompt: 'Extract structured meeting notes. Identify action items with owners and deadlines, key decisions, and follow-up items from my sources.' },
]


