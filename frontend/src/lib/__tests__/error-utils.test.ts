import { describe, it, expect } from 'vitest'
import {
    getErrorMessage,
    isTierLimitError,
    getTierLimitInfo,
    getTierDisplayName,
} from '../error-utils'

describe('getErrorMessage', () => {
    it('returns string detail from response', () => {
        const error = { response: { data: { detail: 'File too large' } } }
        expect(getErrorMessage(error)).toBe('File too large')
    })

    it('returns fallback when no detail', () => {
        expect(getErrorMessage({}, 'Fallback')).toBe('Fallback')
    })

    it('joins Pydantic validation array', () => {
        const error = {
            response: { data: { detail: [{ msg: 'field required' }, { msg: 'invalid type' }] } },
        }
        expect(getErrorMessage(error)).toBe('field required; invalid type')
    })
})

describe('isTierLimitError', () => {
    it('returns true for 402 + TIER_LIMIT error_code', () => {
        const error = {
            response: {
                status: 402,
                data: { error_code: 'TIER_LIMIT', detail: 'Upgrade', required_tier: 'starter' },
            },
        }
        expect(isTierLimitError(error)).toBe(true)
    })

    it('returns false for 422 validation error', () => {
        const error = {
            response: { status: 422, data: { detail: 'Invalid input' } },
        }
        expect(isTierLimitError(error)).toBe(false)
    })

    it('returns false for 402 without error_code', () => {
        const error = {
            response: { status: 402, data: { detail: 'Payment required' } },
        }
        expect(isTierLimitError(error)).toBe(false)
    })

    it('returns false for null error', () => {
        expect(isTierLimitError(null)).toBe(false)
        expect(isTierLimitError(undefined)).toBe(false)
    })
})

describe('getTierLimitInfo', () => {
    it('extracts tier limit details', () => {
        const error = {
            response: {
                status: 402,
                data: {
                    detail: 'Image uploads require the Starter plan.',
                    error_code: 'TIER_LIMIT',
                    required_tier: 'starter',
                    feature: 'vision_captioning',
                },
            },
        }
        const info = getTierLimitInfo(error)
        expect(info.message).toBe('Image uploads require the Starter plan.')
        expect(info.requiredTier).toBe('starter')
        expect(info.feature).toBe('vision_captioning')
    })

    it('returns defaults for missing fields', () => {
        const info = getTierLimitInfo({})
        expect(info.message).toBe('This feature requires a plan upgrade.')
        expect(info.requiredTier).toBeNull()
        expect(info.feature).toBeNull()
    })
})

describe('getTierDisplayName', () => {
    it('maps known tiers', () => {
        expect(getTierDisplayName('starter')).toBe('Starter ($15/mo)')
        expect(getTierDisplayName('pro')).toBe('Pro ($49/mo)')
        expect(getTierDisplayName('business')).toBe('Business ($199/mo)')
    })

    it('returns raw tier for unknown tiers', () => {
        expect(getTierDisplayName('enterprise')).toBe('enterprise')
    })

    it('returns generic label for null', () => {
        expect(getTierDisplayName(null)).toBe('a higher plan')
    })
})
