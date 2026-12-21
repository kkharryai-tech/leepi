/**
 * Chat confidence thresholds and no-results detection config.
 *
 * Controls how the UI renders assistant messages based on confidence:
 * - Very low (< noResultsThreshold): "No Results" card with action buttons
 * - Low (< lowThreshold): Answer shown with amber badge + suggested questions
 * - Normal (>= lowThreshold): Standard message bubble
 *
 * Thresholds are fetched from the backend (`GET /chat/config`) and cached.
 * Falls back to hardcoded defaults if the API is unreachable.
 *
 * When confidence_score is unavailable (WS streaming path), the system
 * falls back to pattern matching on the response text + citation count.
 */

import api from '@/lib/api'

// ─── Defaults (used until API responds, or as fallback) ─────────────────────

const DEFAULT_NO_RESULTS_THRESHOLD = 0.3
const DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.6

// ─── Cached thresholds ──────────────────────────────────────────────────────

let _noResultsThreshold = DEFAULT_NO_RESULTS_THRESHOLD
let _lowConfidenceThreshold = DEFAULT_LOW_CONFIDENCE_THRESHOLD
let _fetched = false

/** Exported for tests and direct access */
export const NO_RESULTS_THRESHOLD = DEFAULT_NO_RESULTS_THRESHOLD
export const LOW_CONFIDENCE_THRESHOLD = DEFAULT_LOW_CONFIDENCE_THRESHOLD

/**
 * Fetch thresholds from backend. Caches result — safe to call repeatedly.
 * Silently falls back to defaults on error.
 */
export async function fetchConfidenceConfig(): Promise<{
    noResultsThreshold: number
    lowConfidenceThreshold: number
}> {
    if (_fetched) {
        return {
            noResultsThreshold: _noResultsThreshold,
            lowConfidenceThreshold: _lowConfidenceThreshold,
        }
    }
    try {
        const { data } = await api.get('/chat/config')
        _noResultsThreshold = data.confidence_no_results_threshold ?? DEFAULT_NO_RESULTS_THRESHOLD
        _lowConfidenceThreshold = data.confidence_low_threshold ?? DEFAULT_LOW_CONFIDENCE_THRESHOLD
        _fetched = true
    } catch {
        // API unreachable — keep defaults
    }
    return {
        noResultsThreshold: _noResultsThreshold,
        lowConfidenceThreshold: _lowConfidenceThreshold,
    }
}

/**
 * Reset cached state (for testing only).
 */
export function _resetConfigCache(): void {
    _noResultsThreshold = DEFAULT_NO_RESULTS_THRESHOLD
    _lowConfidenceThreshold = DEFAULT_LOW_CONFIDENCE_THRESHOLD
    _fetched = false
}

/**
 * Text patterns indicating the model couldn't find relevant information.
 * Used as fallback when confidence_score is not available (WS streaming path).
 * Case-insensitive matching.
 */
export const NO_RESULTS_PATTERNS = [
    "don't have enough information",
    "couldn't find relevant",
    "no relevant information",
    "unable to find",
    "not enough context",
    "cannot answer",
    "don't have sufficient",
    "no information available",
    "unfortunately, i don't have",
    "i couldn't find any",
    "no relevant documents",
    "i don't have access to",
] as const

/**
 * Determine the confidence tier for an assistant message.
 *
 * Uses confidence_score when available, otherwise falls back to
 * pattern matching + citation count heuristics.
 */
export type ConfidenceTier = 'no_results' | 'low' | 'normal'

export function getConfidenceTier(
    confidenceScore: number | undefined,
    content: string,
    sourcesCount: number,
): ConfidenceTier {
    // When confidence score is available (REST path), use cached thresholds
    if (confidenceScore !== undefined && confidenceScore !== null) {
        if (confidenceScore < _noResultsThreshold && sourcesCount === 0) return 'no_results'
        if (confidenceScore < _lowConfidenceThreshold) return 'low'
        return 'normal'
    }

    // Fallback: pattern matching + citation count (WS streaming path)
    const lowerContent = content.toLowerCase()
    const matchesNoResults = NO_RESULTS_PATTERNS.some(
        (pattern) => lowerContent.includes(pattern)
    )

    if (matchesNoResults && sourcesCount === 0) return 'no_results'
    if (matchesNoResults || sourcesCount === 0) return 'low'
    return 'normal'
}
