import { describe, it, expect } from 'vitest'
import { cleanDocumentTitle } from '../format-utils'

describe('cleanDocumentTitle', () => {
    it('strips trailing hex hash suffix with underscore separator', () => {
        expect(cleanDocumentTitle('walnut_guide_5b75b12a')).toBe('Walnut Guide')
    })

    it('strips trailing hex hash suffix with hyphen separator', () => {
        expect(cleanDocumentTitle('my-research-paper-abc123def')).toBe('My Research Paper')
    })

    it('preserves trailing numbers that are not hex hashes', () => {
        expect(cleanDocumentTitle('annual_report_2024')).toBe('Annual Report 2024')
    })

    it('returns already-clean titles unchanged', () => {
        expect(cleanDocumentTitle('Biology Textbook')).toBe('Biology Textbook')
    })

    it('title-cases single word', () => {
        expect(cleanDocumentTitle('report')).toBe('Report')
    })

    it('returns empty string for empty input', () => {
        expect(cleanDocumentTitle('')).toBe('')
    })

    it('returns original when input is only a hash', () => {
        expect(cleanDocumentTitle('5b75b12a')).toBe('5b75b12a')
    })

    it('handles mixed underscores and hyphens with trailing hash', () => {
        expect(cleanDocumentTitle('doc_name-with_mixed-separators_ab12cd34')).toBe('Doc Name With Mixed Separators')
    })

    it('handles file with extension already stripped (just stem)', () => {
        expect(cleanDocumentTitle('quarterly_earnings_q3_2024')).toBe('Quarterly Earnings Q3 2024')
    })

    it('does not strip short suffixes (less than 6 hex chars)', () => {
        expect(cleanDocumentTitle('doc_abc12')).toBe('Doc Abc12')
    })

    it('handles title with only underscores', () => {
        expect(cleanDocumentTitle('hello_world')).toBe('Hello World')
    })

    it('preserves words that happen to contain hex-like chars', () => {
        expect(cleanDocumentTitle('cafe_facade')).toBe('Cafe Facade')
    })
})
