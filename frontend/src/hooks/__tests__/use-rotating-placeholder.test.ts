/**
 * Tests for useRotatingPlaceholder hook — rotating prompt examples.
 */
import { renderHook, act } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { useRotatingPlaceholder, PLACEHOLDERS, ROTATION_INTERVAL } from '../use-rotating-placeholder'

describe('useRotatingPlaceholder', () => {
    beforeEach(() => {
        vi.useFakeTimers()
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    it('returns the first placeholder initially', () => {
        const { result } = renderHook(() => useRotatingPlaceholder())
        expect(result.current).toBe(PLACEHOLDERS[0])
    })

    it('cycles to next placeholder after ROTATION_INTERVAL', () => {
        const { result } = renderHook(() => useRotatingPlaceholder())
        expect(result.current).toBe(PLACEHOLDERS[0])

        act(() => { vi.advanceTimersByTime(ROTATION_INTERVAL) })
        expect(result.current).toBe(PLACEHOLDERS[1])

        act(() => { vi.advanceTimersByTime(ROTATION_INTERVAL) })
        expect(result.current).toBe(PLACEHOLDERS[2])
    })

    it('wraps around to first placeholder after last', () => {
        const { result } = renderHook(() => useRotatingPlaceholder())

        // Advance through all placeholders
        for (let i = 0; i < PLACEHOLDERS.length; i++) {
            act(() => { vi.advanceTimersByTime(ROTATION_INTERVAL) })
        }

        // Should be back to first
        expect(result.current).toBe(PLACEHOLDERS[0])
    })

    it('exports PLACEHOLDERS array with at least 3 entries', () => {
        expect(Array.isArray(PLACEHOLDERS)).toBe(true)
        expect(PLACEHOLDERS.length).toBeGreaterThanOrEqual(3)
        // All entries should be non-empty strings
        for (const p of PLACEHOLDERS) {
            expect(typeof p).toBe('string')
            expect(p.length).toBeGreaterThan(10)
        }
    })
})
