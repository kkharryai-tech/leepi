import { describe, it, expect } from 'vitest'
import {
  snakeToCamel,
  camelToSnake,
  transformResponseKeys,
  transformRequestKeys,
  transformDates,
} from '../api-transformer'

describe('API Transformer', () => {
  describe('snakeToCamel', () => {
    it('converts snake_case to camelCase', () => {
      expect(snakeToCamel('org_id')).toBe('orgId')
      expect(snakeToCamel('full_name')).toBe('fullName')
      expect(snakeToCamel('created_at')).toBe('createdAt')
      expect(snakeToCamel('document_id')).toBe('documentId')
      expect(snakeToCamel('vendor_id')).toBe('vendorId')
    })

    it('handles single words', () => {
      expect(snakeToCamel('email')).toBe('email')
      expect(snakeToCamel('id')).toBe('id')
    })
  })

  describe('camelToSnake', () => {
    it('converts camelCase to snake_case', () => {
      expect(camelToSnake('orgId')).toBe('org_id')
      expect(camelToSnake('fullName')).toBe('full_name')
      expect(camelToSnake('createdAt')).toBe('created_at')
      expect(camelToSnake('documentId')).toBe('document_id')
      expect(camelToSnake('vendorId')).toBe('vendor_id')
    })

    it('handles single words', () => {
      expect(camelToSnake('email')).toBe('email')
      expect(camelToSnake('id')).toBe('id')
    })
  })

  describe('transformResponseKeys', () => {
    it('transforms flat object keys from snake_case to camelCase', () => {
      const input = {
        org_id: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        full_name: 'John Doe',
        created_at: '2026-01-23T10:30:00Z',
      }

      const expected = {
        orgId: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        fullName: 'John Doe',
        createdAt: '2026-01-23T10:30:00Z',
      }

      expect(transformResponseKeys(input)).toEqual(expected)
    })

    it('transforms nested objects', () => {
      const input = {
        user: {
          org_id: '123',
          full_name: 'Jane Smith',
          profile: {
            first_name: 'Jane',
            last_name: 'Smith',
          },
        },
      }

      const expected = {
        user: {
          orgId: '123',
          fullName: 'Jane Smith',
          profile: {
            firstName: 'Jane',
            lastName: 'Smith',
          },
        },
      }

      expect(transformResponseKeys(input)).toEqual(expected)
    })

    it('transforms arrays of objects', () => {
      const input = [
        { vendor_id: '1', vendor_name: 'Amazon' },
        { vendor_id: '2', vendor_name: 'Google' },
      ]

      const expected = [
        { vendorId: '1', vendorName: 'Amazon' },
        { vendorId: '2', vendorName: 'Google' },
      ]

      expect(transformResponseKeys(input)).toEqual(expected)
    })

    it('handles null and undefined', () => {
      expect(transformResponseKeys(null)).toBe(null)
      expect(transformResponseKeys(undefined)).toBe(undefined)
    })

    it('handles primitives', () => {
      expect(transformResponseKeys('test')).toBe('test')
      expect(transformResponseKeys(123)).toBe(123)
      expect(transformResponseKeys(true)).toBe(true)
    })

    it('preserves Date objects', () => {
      const date = new Date()
      expect(transformResponseKeys(date)).toBe(date)
    })
  })

  describe('transformRequestKeys', () => {
    it('transforms flat object keys from camelCase to snake_case', () => {
      const input = {
        orgId: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        fullName: 'John Doe',
        createdAt: '2026-01-23T10:30:00Z',
      }

      const expected = {
        org_id: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        full_name: 'John Doe',
        created_at: '2026-01-23T10:30:00Z',
      }

      expect(transformRequestKeys(input)).toEqual(expected)
    })

    it('transforms nested objects', () => {
      const input = {
        user: {
          orgId: '123',
          fullName: 'Jane Smith',
          profile: {
            firstName: 'Jane',
            lastName: 'Smith',
          },
        },
      }

      const expected = {
        user: {
          org_id: '123',
          full_name: 'Jane Smith',
          profile: {
            first_name: 'Jane',
            last_name: 'Smith',
          },
        },
      }

      expect(transformRequestKeys(input)).toEqual(expected)
    })

    it('transforms arrays of objects', () => {
      const input = [
        { vendorId: '1', vendorName: 'Amazon' },
        { vendorId: '2', vendorName: 'Google' },
      ]

      const expected = [
        { vendor_id: '1', vendor_name: 'Amazon' },
        { vendor_id: '2', vendor_name: 'Google' },
      ]

      expect(transformRequestKeys(input)).toEqual(expected)
    })

    it('preserves File objects', () => {
      const file = new File(['content'], 'test.txt')
      expect(transformRequestKeys(file)).toBe(file)
    })

    it('preserves FormData', () => {
      const formData = new FormData()
      expect(transformRequestKeys(formData)).toBe(formData)
    })
  })

  describe('real-world scenarios', () => {
    it('transforms auth/me response', () => {
      const apiResponse = {
        id: 'c3195fdf-2c4d-446c-9cd0-afd44dcfd07b',
        email: 'test@example.com',
        full_name: 'Test User',
        org_id: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        is_verified: true,
        created_at: '2026-01-23T10:30:00Z',
      }

      const frontendData = transformResponseKeys(apiResponse)

      expect(frontendData).toEqual({
        id: 'c3195fdf-2c4d-446c-9cd0-afd44dcfd07b',
        email: 'test@example.com',
        fullName: 'Test User',
        orgId: '676cce55-acde-45ee-b2f0-0d3a71c47717',
        isVerified: true,
        createdAt: '2026-01-23T10:30:00Z',
      })
    })

    it('transforms document list response', () => {
      const apiResponse = [
        {
          id: 'doc-1',
          document_id: 'doc-1',
          file_name: 'test.pdf',
          created_at: '2026-01-23T10:00:00Z',
          chunk_count: 5,
        },
        {
          id: 'doc-2',
          document_id: 'doc-2',
          file_name: 'report.docx',
          created_at: '2026-01-23T11:00:00Z',
          chunk_count: 10,
        },
      ]

      const frontendData = transformResponseKeys(apiResponse)

      expect(frontendData).toEqual([
        {
          id: 'doc-1',
          documentId: 'doc-1',
          fileName: 'test.pdf',
          createdAt: '2026-01-23T10:00:00Z',
          chunkCount: 5,
        },
        {
          id: 'doc-2',
          documentId: 'doc-2',
          fileName: 'report.docx',
          createdAt: '2026-01-23T11:00:00Z',
          chunkCount: 10,
        },
      ])
    })

    it('transforms bookkeeper vendor request', () => {
      const frontendRequest = {
        vendorName: 'Amazon',
        vendorEmail: 'vendor@amazon.com',
        defaultCategoryId: 'cat-123',
      }

      const apiRequest = transformRequestKeys(frontendRequest)

      expect(apiRequest).toEqual({
        vendor_name: 'Amazon',
        vendor_email: 'vendor@amazon.com',
        default_category_id: 'cat-123',
      })
    })

    it('transforms citation response from backend', () => {
      const apiResponse = {
        document_title: 'Climate Report',
        relevance_score: 0.95,
        document_id: 'doc-1',
        page_number: 7,
      }
      expect(transformResponseKeys(apiResponse)).toEqual({
        documentTitle: 'Climate Report',
        relevanceScore: 0.95,
        documentId: 'doc-1',
        pageNumber: 7,
      })
    })

    it('transforms chat message request with document IDs', () => {
      const input = {
        content: 'Hello',
        documentIds: ['doc-1', 'doc-2'],
        webSearchEnabled: true,
      }
      expect(transformRequestKeys(input)).toEqual({
        content: 'Hello',
        document_ids: ['doc-1', 'doc-2'],
        web_search_enabled: true,
      })
    })
  })

  // =====================
  // Edge cases
  // =====================

  describe('binary data preservation', () => {
    it('preserves Blob objects (does not transform to empty object)', () => {
      const blob = new Blob(['binary PDF content'], { type: 'application/pdf' })
      const result = transformResponseKeys(blob)
      expect(result).toBe(blob)
    })

    it('preserves ArrayBuffer objects', () => {
      const buffer = new ArrayBuffer(16)
      const result = transformResponseKeys(buffer)
      expect(result).toBe(buffer)
    })

    it('does not destroy Blob in transformRequestKeys either', () => {
      const blob = new Blob(['test'], { type: 'text/plain' })
      const result = transformRequestKeys(blob)
      expect(result).toBe(blob)
    })
  })

  describe('edge cases', () => {
    it('snakeToCamel handles empty string', () => {
      expect(snakeToCamel('')).toBe('')
    })

    it('camelToSnake handles empty string', () => {
      expect(camelToSnake('')).toBe('')
    })

    it('snakeToCamel converts multiple underscores', () => {
      expect(snakeToCamel('created_at_time')).toBe('createdAtTime')
    })

    it('transformResponseKeys handles empty object', () => {
      expect(transformResponseKeys({})).toEqual({})
    })

    it('transformResponseKeys preserves null values in objects', () => {
      expect(transformResponseKeys({ user_name: null, org_id: '1' })).toEqual({
        userName: null,
        orgId: '1',
      })
    })

    it('transformResponseKeys handles deeply nested structures', () => {
      const input = {
        level_one: {
          level_two: {
            level_three: { deep_value: 'found' },
          },
        },
      }
      expect(transformResponseKeys(input)).toEqual({
        levelOne: {
          levelTwo: {
            levelThree: { deepValue: 'found' },
          },
        },
      })
    })

    it('transformRequestKeys returns null as-is', () => {
      expect(transformRequestKeys(null)).toBeNull()
    })

    it('transformRequestKeys returns undefined as-is', () => {
      expect(transformRequestKeys(undefined)).toBeUndefined()
    })

    it('transformRequestKeys returns Date objects as-is', () => {
      const date = new Date('2026-01-01')
      expect(transformRequestKeys(date)).toBe(date)
    })
  })

  // =====================
  // transformDates
  // =====================

  describe('transformDates', () => {
    it('converts ISO date strings to Date objects', () => {
      const input = { createdAt: '2026-01-29T10:30:00Z' }
      const result = transformDates(input)
      expect(result.createdAt).toBeInstanceOf(Date)
      expect(result.createdAt.toISOString()).toBe('2026-01-29T10:30:00.000Z')
    })

    it('converts nested date strings', () => {
      const input = {
        user: {
          createdAt: '2026-01-29T10:30:00Z',
          name: 'John',
        },
      }
      const result = transformDates(input)
      expect(result.user.createdAt).toBeInstanceOf(Date)
      expect(result.user.name).toBe('John')
    })

    it('converts dates inside arrays', () => {
      const input = [
        { createdAt: '2026-01-01T00:00:00Z' },
        { createdAt: '2026-01-02T00:00:00Z' },
      ]
      const result = transformDates(input)
      expect(result[0].createdAt).toBeInstanceOf(Date)
      expect(result[1].createdAt).toBeInstanceOf(Date)
    })

    it('does not convert non-ISO strings', () => {
      const input = { name: 'John', description: 'Not a date' }
      const result = transformDates(input)
      expect(result.name).toBe('John')
      expect(result.description).toBe('Not a date')
    })

    it('returns null as-is', () => {
      expect(transformDates(null)).toBeNull()
    })

    it('returns undefined as-is', () => {
      expect(transformDates(undefined)).toBeUndefined()
    })

    it('returns existing Date objects as-is', () => {
      const date = new Date('2026-01-01')
      expect(transformDates(date)).toBe(date)
    })

    it('returns primitives as-is', () => {
      expect(transformDates('hello')).toBe('hello')
      expect(transformDates(42)).toBe(42)
    })

    it('handles ISO dates with milliseconds', () => {
      const input = { updatedAt: '2026-01-29T10:30:00.123Z' }
      const result = transformDates(input)
      expect(result.updatedAt).toBeInstanceOf(Date)
    })

    it('handles ISO dates without Z suffix', () => {
      const input = { timestamp: '2026-01-29T10:30:00+05:00' }
      const result = transformDates(input)
      expect(result.timestamp).toBeInstanceOf(Date)
    })
  })

  // =====================
  // FM2: Prototype pollution protection
  // =====================

  describe('prototype pollution protection', () => {
    it('transformResponseKeys filters __proto__ key', () => {
      const malicious = JSON.parse('{"__proto__": {"isAdmin": true}, "name": "test"}')
      const result = transformResponseKeys(malicious)
      expect(result.name).toBe('test')
      // __proto__ key must NOT be carried through
      expect(Object.prototype.hasOwnProperty.call(result, '__proto__')).toBe(false)
      // And must NOT pollute Object.prototype
      expect(({} as any).isAdmin).toBeUndefined()
    })

    it('transformResponseKeys filters constructor key', () => {
      const malicious = { constructor: { prototype: { isAdmin: true } }, name: 'test' }
      const result = transformResponseKeys(malicious)
      expect(result.name).toBe('test')
      expect(Object.prototype.hasOwnProperty.call(result, 'constructor')).toBe(false)
    })

    it('transformResponseKeys filters prototype key', () => {
      const malicious = { prototype: { isAdmin: true }, name: 'test' }
      const result = transformResponseKeys(malicious)
      expect(result.name).toBe('test')
      expect(Object.prototype.hasOwnProperty.call(result, 'prototype')).toBe(false)
    })

    it('transformRequestKeys filters __proto__ key', () => {
      const malicious = JSON.parse('{"__proto__": {"isAdmin": true}, "name": "test"}')
      const result = transformRequestKeys(malicious)
      expect(result.name).toBe('test')
      expect(Object.prototype.hasOwnProperty.call(result, '__proto__')).toBe(false)
    })
  })
})
