import { describe, it, expect, vi, beforeEach } from 'vitest'
import {
    getConfidenceTier,
    fetchConfidenceConfig,
    _resetConfigCache,
    NO_RESULTS_THRESHOLD,
    LOW_CONFIDENCE_THRESHOLD,
} from '../chat-confidence'

// Mock the API module
vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
    },
}))

import api from '@/lib/api'

describe('chat-confidence', () => {
    beforeEach(() => {
        _resetConfigCache()
        vi.clearAllMocks()
    })

    describe('default thresholds', () => {
        it('NO_RESULTS_THRESHOLD is 0.3', () => {
            expect(NO_RESULTS_THRESHOLD).toBe(0.3)
        })

        it('LOW_CONFIDENCE_THRESHOLD is 0.6', () => {
            expect(LOW_CONFIDENCE_THRESHOLD).toBe(0.6)
        })
    })

    describe('getConfidenceTier with score', () => {
        it('returns no_results when score < 0.3', () => {
            expect(getConfidenceTier(0.1, 'Some response', 0)).toBe('no_results')
            expect(getConfidenceTier(0.0, 'Some response', 2)).toBe('no_results')
            expect(getConfidenceTier(0.29, 'Some response', 5)).toBe('no_results')
        })

        it('returns low when score >= 0.3 and < 0.6', () => {
            expect(getConfidenceTier(0.3, 'Some response', 0)).toBe('low')
            expect(getConfidenceTier(0.45, 'Some response', 2)).toBe('low')
            expect(getConfidenceTier(0.59, 'Some response', 5)).toBe('low')
        })

        it('returns normal when score >= 0.6', () => {
            expect(getConfidenceTier(0.6, 'Some response', 0)).toBe('normal')
            expect(getConfidenceTier(0.85, 'Some response', 2)).toBe('normal')
            expect(getConfidenceTier(1.0, 'Some response', 5)).toBe('normal')
        })

        it('score takes priority over pattern matching', () => {
            expect(getConfidenceTier(0.9, "I don't have enough information", 0)).toBe('normal')
            expect(getConfidenceTier(0.1, 'Great detailed answer here', 5)).toBe('no_results')
        })
    })

    describe('getConfidenceTier fallback (no score)', () => {
        it('returns no_results when pattern matches AND no sources', () => {
            expect(getConfidenceTier(undefined, "Unfortunately, I don't have enough information", 0))
                .toBe('no_results')
            expect(getConfidenceTier(undefined, "I couldn't find relevant documents for this query.", 0))
                .toBe('no_results')
        })

        it('returns low when pattern matches but has sources', () => {
            expect(getConfidenceTier(undefined, "I don't have enough information to fully answer", 2))
                .toBe('low')
        })

        it('returns low when no pattern match but no sources', () => {
            expect(getConfidenceTier(undefined, "Here is a general response about your topic.", 0))
                .toBe('low')
        })

        it('returns normal when no pattern match and has sources', () => {
            expect(getConfidenceTier(undefined, 'The quarterly revenue was $10M according to the report.', 3))
                .toBe('normal')
        })

        it('is case insensitive for pattern matching', () => {
            expect(getConfidenceTier(undefined, "I DON'T HAVE ENOUGH INFORMATION", 0))
                .toBe('no_results')
        })
    })

    describe('fetchConfidenceConfig', () => {
        it('fetches thresholds from API and caches them', async () => {
            vi.mocked(api.get).mockResolvedValueOnce({
                data: {
                    confidence_no_results_threshold: 0.2,
                    confidence_low_threshold: 0.5,
                },
            })

            const result = await fetchConfidenceConfig()
            expect(result.noResultsThreshold).toBe(0.2)
            expect(result.lowConfidenceThreshold).toBe(0.5)
            expect(api.get).toHaveBeenCalledWith('/chat/config')
        })

        it('uses cached values on subsequent calls', async () => {
            vi.mocked(api.get).mockResolvedValueOnce({
                data: {
                    confidence_no_results_threshold: 0.15,
                    confidence_low_threshold: 0.45,
                },
            })

            await fetchConfidenceConfig()
            const result = await fetchConfidenceConfig()
            expect(result.noResultsThreshold).toBe(0.15)
            expect(result.lowConfidenceThreshold).toBe(0.45)
            expect(api.get).toHaveBeenCalledTimes(1)
        })

        it('falls back to defaults on API error', async () => {
            vi.mocked(api.get).mockRejectedValueOnce(new Error('Network error'))

            const result = await fetchConfidenceConfig()
            expect(result.noResultsThreshold).toBe(0.3)
            expect(result.lowConfidenceThreshold).toBe(0.6)
        })

        it('updates getConfidenceTier thresholds after fetch', async () => {
            vi.mocked(api.get).mockResolvedValueOnce({
                data: {
                    confidence_no_results_threshold: 0.4,
                    confidence_low_threshold: 0.7,
                },
            })

            await fetchConfidenceConfig()

            // Score 0.35 was previously no_results (< 0.3 default), now should be no_results (< 0.4)
            expect(getConfidenceTier(0.35, 'response', 0)).toBe('no_results')
            // Score 0.65 was previously normal (>= 0.6 default), now should be low (< 0.7)
            expect(getConfidenceTier(0.65, 'response', 0)).toBe('low')
        })

        it('_resetConfigCache restores defaults', async () => {
            vi.mocked(api.get).mockResolvedValueOnce({
                data: {
                    confidence_no_results_threshold: 0.4,
                    confidence_low_threshold: 0.7,
                },
            })

            await fetchConfidenceConfig()
            _resetConfigCache()

            // After reset, defaults should be restored
            expect(getConfidenceTier(0.35, 'response', 0)).toBe('low') // 0.35 >= 0.3 default
            expect(getConfidenceTier(0.65, 'response', 0)).toBe('normal') // 0.65 >= 0.6 default
        })
    })
})
