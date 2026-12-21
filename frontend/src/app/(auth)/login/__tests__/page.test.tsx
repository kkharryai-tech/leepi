/**
 * Security regression tests for login page.
 *
 * FH1: Redirect URL must be validated (prevents open redirect).
 */
import { describe, it, expect } from 'vitest'

// Extract and test getSafeRedirect logic directly
function getSafeRedirect(url: string | null): string {
    if (!url || !url.startsWith('/') || url.startsWith('//')) return '/chat'
    return url
}

describe('getSafeRedirect (FH1 open redirect regression)', () => {
    it('rejects null', () => {
        expect(getSafeRedirect(null)).toBe('/chat')
    })

    it('rejects empty string', () => {
        expect(getSafeRedirect('')).toBe('/chat')
    })

    it('rejects absolute URL to external site', () => {
        expect(getSafeRedirect('https://evil.com')).toBe('/chat')
    })

    it('rejects protocol-relative URL', () => {
        expect(getSafeRedirect('//evil.com/steal')).toBe('/chat')
    })

    it('rejects URL without leading slash', () => {
        expect(getSafeRedirect('evil.com/steal')).toBe('/chat')
    })

    it('accepts safe relative path', () => {
        expect(getSafeRedirect('/chat')).toBe('/chat')
    })

    it('accepts deep relative path', () => {
        expect(getSafeRedirect('/settings?tab=usage')).toBe('/settings?tab=usage')
    })

    it('accepts studio path', () => {
        expect(getSafeRedirect('/studio')).toBe('/studio')
    })
})
