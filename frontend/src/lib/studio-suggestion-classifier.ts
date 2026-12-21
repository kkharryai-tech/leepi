/**
 * Studio Suggestion Classifier — maps the current chat exchange
 * to the best-matching WorkflowTemplate.
 *
 * Adapted from backend WorkflowIntentRouter (generation_intents.py).
 * Frontend-only, pure functions, zero backend dependencies.
 *
 * Classifies the CURRENT user query + assistant response only (not historical).
 */

import { WORKFLOW_TEMPLATES, type WorkflowTemplate } from '@/components/workflows/builder/types'

/** A classified suggestion with the matched template and display metadata. */
export interface StudioSuggestion {
    template: WorkflowTemplate
    /** User-facing action label, e.g. "Create flashcards in Studio" */
    actionLabel: string
    /** Confidence of the match (0–1). Exponential: min(0.95, 1 - 0.4^matchCount). */
    confidence: number
    /** Which intent was matched (for debugging). */
    matchedIntent: string
}

/** Intent rule: keywords mapped to a template ID and action label. */
interface IntentRule {
    name: string
    keywords: RegExp[]
    templateId: string
    actionLabel: string
}

/**
 * Intent rules checked in order. The rule with the MOST keyword hits wins.
 * Ties broken by array order (earlier = higher priority).
 */
const INTENT_RULES: IntentRule[] = [
    {
        name: 'study',
        keywords: [
            /\bflashcard/i, /\bflashcards/i, /\bmemorize/i, /\bmemorise/i,
            /\btest\s+me/i, /\breview\s+questions/i, /\bexam\s+prep/i,
        ],
        templateId: 'flashcard_generator',
        actionLabel: 'Create flashcards in Studio',
    },
    {
        name: 'quiz',
        keywords: [
            /\bquiz/i, /\bmultiple\s+choice/i, /\btest\s+questions/i,
            /\bpractice\s+test/i, /\bpractice\s+exam/i,
        ],
        templateId: 'quiz_generator',
        actionLabel: 'Generate a quiz in Studio',
    },
    {
        name: 'presentation',
        keywords: [
            /\bpresentation/i, /\bslide\b/i, /\bslides\b/i, /\bslide\s+deck/i,
            /\bdeck\b/i, /\bpowerpoint/i, /\bpptx/i, /\bkeynote/i,
        ],
        templateId: 'presentation_generator',
        actionLabel: 'Build a presentation in Studio',
    },
    {
        name: 'compare',
        keywords: [
            /\bcompare/i, /\bcomparison/i, /\bcontrast/i, /\bvs\b/i,
            /\bversus/i, /\bside\s+by\s+side/i, /\bdifference/i,
        ],
        templateId: 'comparison_analysis',
        actionLabel: 'Compare in Studio',
    },
    {
        name: 'report',
        keywords: [
            /\breport\b/i, /\bexecutive\s+summary/i, /\bbriefing/i,
            /\bwhitepaper/i, /\bexecutive\s+brief/i, /\baudit\b/i,
        ],
        templateId: 'executive_brief',
        actionLabel: 'Generate a report in Studio',
    },
    {
        name: 'extract',
        keywords: [
            /\binvoice/i, /\breceipt/i, /\bextract\s+data/i,
            /\bextract\s+all/i, /\bpull\s+out/i, /\bline\s+items/i,
        ],
        templateId: 'data_extractor',
        actionLabel: 'Extract data in Studio',
    },
    {
        name: 'summarize',
        keywords: [
            /\bsummarize/i, /\bsummary\b/i, /\boverview\b/i, /\bkey\s+points/i,
            /\btldr/i, /\btl;dr/i, /\brecap/i,
        ],
        templateId: 'document_summary',
        actionLabel: 'Get a structured summary in Studio',
    },
    {
        name: 'budget',
        keywords: [
            /\bbudget/i, /\bexpense/i, /\bspending/i, /\bfinancial\s+plan/i,
            /\bsavings\b/i, /\bincome\b/i,
        ],
        templateId: 'data_extractor',
        actionLabel: 'Extract financial data in Studio',
    },
    {
        name: 'study_guide',
        keywords: [
            /\bstudy\b/i, /\blearn\b/i, /\bteach\s+me/i, /\bexplain\b/i,
            /\btutorial/i, /\blesson/i,
        ],
        templateId: 'study_guide',
        actionLabel: 'Create study materials in Studio',
    },
]

/** Templates to rotate through for count-based fallback (crowd-pleasers). */
const FALLBACK_TEMPLATE_IDS = [
    'executive_brief',
    'flashcard_generator',
    'presentation_generator',
    'comparison_analysis',
    'study_guide',
]

/**
 * Exponential confidence: min(0.95, 1 - 0.4^matchCount)
 *   1 hit → 0.60, 2 hits → 0.84, 3 hits → 0.94, 4+ → 0.95 (capped)
 */
function computeConfidence(matchCount: number): number {
    return Math.min(0.95, 1 - Math.pow(0.4, matchCount))
}

/**
 * Classify the current chat exchange against intent rules.
 *
 * @param userQuery - The latest user message content.
 * @param assistantResponse - The latest assistant response content.
 * @returns StudioSuggestion or null if no keywords match.
 */
export function classifyIntent(
    userQuery: string,
    assistantResponse: string,
): StudioSuggestion | null {
    const combined = `${userQuery} ${assistantResponse}`.toLowerCase()
    if (combined.trim().length === 0) return null

    let bestRule: IntentRule | null = null
    let bestCount = 0

    for (const rule of INTENT_RULES) {
        const matchCount = rule.keywords.filter(kw => kw.test(combined)).length
        if (matchCount > bestCount) {
            bestCount = matchCount
            bestRule = rule
        }
    }

    if (!bestRule || bestCount === 0) return null

    const template = WORKFLOW_TEMPLATES.find(t => t.id === bestRule!.templateId)
    if (!template) return null

    return {
        template,
        actionLabel: bestRule.actionLabel,
        confidence: computeConfidence(bestCount),
        matchedIntent: bestRule.name,
    }
}

/**
 * Get a fallback suggestion by cycling through popular templates.
 *
 * @param cycleIndex - Monotonically increasing index (e.g., assistantCount / interval - 1).
 * @returns StudioSuggestion with a generic action label.
 */
export function getFallbackSuggestion(cycleIndex: number): StudioSuggestion | null {
    const templateId = FALLBACK_TEMPLATE_IDS[cycleIndex % FALLBACK_TEMPLATE_IDS.length]
    const template = WORKFLOW_TEMPLATES.find(t => t.id === templateId)
    if (!template) return null

    return {
        template,
        actionLabel: `Try ${template.displayName} in Studio`,
        confidence: 0.5,
        matchedIntent: 'fallback',
    }
}
