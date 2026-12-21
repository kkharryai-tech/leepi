/**
 * Tests for studio-suggestion-classifier — pure intent classification
 * that maps current chat exchange → workflow template suggestion.
 */

import { describe, it, expect } from 'vitest'
import {
    classifyIntent,
    getFallbackSuggestion,
    type StudioSuggestion,
} from '../studio-suggestion-classifier'

describe('classifyIntent', () => {
    it('returns null for empty query and response', () => {
        expect(classifyIntent('', '')).toBeNull()
    })

    it('returns null for irrelevant content', () => {
        expect(classifyIntent('what is the weather today?', 'The weather is sunny.')).toBeNull()
    })

    // ── Intent matching ──

    it('matches study intent for flashcard keywords', () => {
        const result = classifyIntent('can you make flashcards from this?', 'Sure, here are the key concepts...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('study')
        expect(result!.template.id).toBe('flashcard_generator')
        expect(result!.actionLabel).toContain('flashcards')
    })

    it('matches quiz intent for quiz keywords', () => {
        const result = classifyIntent('generate a practice test for me', 'Here are some practice questions...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('quiz')
        expect(result!.template.id).toBe('quiz_generator')
    })

    it('matches presentation intent for slide keywords', () => {
        const result = classifyIntent('turn this into a slide deck', 'Here is a structured presentation outline...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('presentation')
        expect(result!.template.id).toBe('presentation_generator')
    })

    it('matches compare intent for comparison keywords', () => {
        const result = classifyIntent('compare these two approaches', 'Here is a comparison of the approaches...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('compare')
        expect(result!.template.id).toBe('comparison_analysis')
    })

    it('matches report intent for report keywords', () => {
        const result = classifyIntent('create an executive summary briefing', 'Here is the executive summary...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('report')
        expect(result!.template.id).toBe('executive_brief')
    })

    it('matches extract intent for invoice keywords', () => {
        const result = classifyIntent('extract data from this invoice receipt', 'I found the following line items...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('extract')
        expect(result!.template.id).toBe('data_extractor')
    })

    it('matches summarize intent for summary keywords', () => {
        const result = classifyIntent('give me a tldr summary', 'Here is the key points overview...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('summarize')
        expect(result!.template.id).toBe('document_summary')
    })

    it('matches budget intent for financial keywords', () => {
        const result = classifyIntent('help me plan my budget and track expenses', 'Here is your spending breakdown...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('budget')
        expect(result!.template.id).toBe('data_extractor')
    })

    it('matches study_guide intent for learning keywords', () => {
        const result = classifyIntent('teach me about this topic', 'Let me explain the concept...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('study_guide')
        expect(result!.template.id).toBe('study_guide')
    })

    // ── Priority ordering ──

    it('prioritizes study over study_guide when flashcard keyword present', () => {
        // "flashcard" + "study" — study (priority 1) should win over study_guide (priority 9)
        const result = classifyIntent('help me study with flashcards', 'Here are some flashcards...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('study')
    })

    it('prioritizes quiz over study_guide for quiz keywords', () => {
        const result = classifyIntent('give me a practice test to study', 'Here is a practice test...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('quiz')
    })

    // ── Word boundaries ──

    it('uses word boundaries — "generate" does not match "rate"', () => {
        const result = classifyIntent('what is the interest rate?', 'The rate is 5%.')
        expect(result).toBeNull()
    })

    it('uses word boundaries — "vs" matches as whole word', () => {
        const result = classifyIntent('option A vs option B', 'Here is the comparison...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('compare')
    })

    // ── Classifies current exchange only ──

    it('classifies based on query content', () => {
        const result = classifyIntent('I want to compare these documents', '')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('compare')
    })

    it('classifies based on response content too', () => {
        const result = classifyIntent('what does this say?', 'Here is a comparison of the two sections...')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('compare')
    })

    // ── Exponential confidence scoring ──

    it('returns confidence ~0.6 for 1 keyword hit', () => {
        const result = classifyIntent('compare', 'ok')
        expect(result).not.toBeNull()
        expect(result!.confidence).toBeCloseTo(0.6, 1)
    })

    it('returns confidence ~0.84 for 2 keyword hits', () => {
        const result = classifyIntent('compare the contrast', 'differences...')
        expect(result).not.toBeNull()
        expect(result!.confidence).toBeGreaterThan(0.8)
    })

    it('returns confidence ~0.94 for 3 keyword hits', () => {
        const result = classifyIntent('compare and contrast these vs each other', '')
        expect(result).not.toBeNull()
        expect(result!.confidence).toBeGreaterThan(0.9)
    })

    it('caps confidence at 0.95', () => {
        const result = classifyIntent(
            'compare contrast difference versus side by side',
            'comparison vs analysis',
        )
        expect(result).not.toBeNull()
        expect(result!.confidence).toBeLessThanOrEqual(0.95)
    })

    // ── Picks best rule by match count ──

    it('picks the intent with the most keyword hits when multiple match', () => {
        // "compare contrast difference" = 3 hits for compare
        // "summary" = 1 hit for summarize
        const result = classifyIntent('compare contrast difference and give a summary', '')
        expect(result).not.toBeNull()
        expect(result!.matchedIntent).toBe('compare')
    })
})

describe('getFallbackSuggestion', () => {
    it('returns executive_brief for cycleIndex 0', () => {
        const result = getFallbackSuggestion(0)
        expect(result).not.toBeNull()
        expect(result!.template.id).toBe('executive_brief')
    })

    it('returns flashcard_generator for cycleIndex 1', () => {
        const result = getFallbackSuggestion(1)
        expect(result).not.toBeNull()
        expect(result!.template.id).toBe('flashcard_generator')
    })

    it('cycles through 5 templates', () => {
        const ids = [0, 1, 2, 3, 4].map(i => getFallbackSuggestion(i)!.template.id)
        expect(new Set(ids).size).toBe(5)
    })

    it('wraps around after 5 cycles', () => {
        const first = getFallbackSuggestion(0)
        const sixth = getFallbackSuggestion(5)
        expect(first!.template.id).toBe(sixth!.template.id)
    })

    it('returns confidence of 0.5 for all fallbacks', () => {
        for (let i = 0; i < 5; i++) {
            expect(getFallbackSuggestion(i)!.confidence).toBe(0.5)
        }
    })

    it('returns matchedIntent as "fallback"', () => {
        expect(getFallbackSuggestion(0)!.matchedIntent).toBe('fallback')
    })

    it('includes actionLabel with template display name', () => {
        const result = getFallbackSuggestion(0)
        expect(result!.actionLabel).toContain(result!.template.displayName)
    })
})
