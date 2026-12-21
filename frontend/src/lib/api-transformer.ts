/**
 * Transform snake_case API responses to camelCase for frontend use.
 * Also transforms camelCase requests to snake_case for backend.
 *
 * Usage: Automatically applied via axios interceptors in api.ts
 */

/** Keys that must never be copied during object key transformation (prototype pollution). */
const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])

/**
 * Convert snake_case string to camelCase
 * Example: "org_id" → "orgId", "full_name" → "fullName"
 */
export function snakeToCamel(str: string): string {
  return str.replace(/_([a-z])/g, (_, letter) => letter.toUpperCase())
}

/**
 * Convert camelCase string to snake_case
 * Example: "orgId" → "org_id", "fullName" → "full_name"
 */
export function camelToSnake(str: string): string {
  return str.replace(/[A-Z]/g, (letter) => `_${letter.toLowerCase()}`)
}

/**
 * Recursively transform all object keys from snake_case to camelCase
 * Handles nested objects and arrays
 *
 * @param obj - Object to transform (can be object, array, or primitive)
 * @returns Transformed object with camelCase keys
 */
export function transformResponseKeys<T = any>(obj: any): T {
  if (obj === null || obj === undefined) return obj as T
  if (typeof obj !== 'object') return obj as T
  if (obj instanceof Date) return obj as T
  if (obj instanceof Blob) return obj as T
  if (obj instanceof ArrayBuffer) return obj as T
  if (Array.isArray(obj)) return obj.map(transformResponseKeys) as any

  return Object.keys(obj).reduce((acc, key) => {
    if (DANGEROUS_KEYS.has(key)) return acc
    const camelKey = snakeToCamel(key)
    const value = obj[key]

    // Recursively transform nested objects
    acc[camelKey] = transformResponseKeys(value)
    return acc
  }, {} as any)
}

/**
 * Recursively transform all object keys from camelCase to snake_case
 * Handles nested objects and arrays
 *
 * @param obj - Object to transform (can be object, array, or primitive)
 * @returns Transformed object with snake_case keys
 */
export function transformRequestKeys(obj: any): any {
  if (obj === null || obj === undefined) return obj
  if (typeof obj !== 'object') return obj
  if (obj instanceof Date) return obj
  if (obj instanceof File) return obj  // Don't transform File objects
  if (obj instanceof FormData) return obj  // Don't transform FormData
  if (obj instanceof Blob) return obj  // Don't transform Blob binary data
  if (obj instanceof ArrayBuffer) return obj  // Don't transform ArrayBuffer binary data
  if (Array.isArray(obj)) return obj.map(transformRequestKeys)

  return Object.keys(obj).reduce((acc, key) => {
    if (DANGEROUS_KEYS.has(key)) return acc
    const snakeKey = camelToSnake(key)
    const value = obj[key]

    // Recursively transform nested objects
    acc[snakeKey] = transformRequestKeys(value)
    return acc
  }, {} as any)
}

/**
 * Convert date strings to Date objects
 * Detects ISO 8601 format: 2026-01-23T10:30:00Z
 *
 * @param obj - Object containing potential date strings
 * @returns Object with date strings converted to Date objects
 */
export function transformDates(obj: any): any {
  if (obj === null || obj === undefined) return obj
  if (typeof obj !== 'object') return obj
  if (obj instanceof Date) return obj
  if (Array.isArray(obj)) return obj.map(transformDates)

  return Object.keys(obj).reduce((acc, key) => {
    const value = obj[key]

    // Check if value looks like ISO date string
    if (
      typeof value === 'string' &&
      /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/.test(value)
    ) {
      acc[key] = new Date(value)
    } else {
      acc[key] = transformDates(value)
    }
    return acc
  }, {} as any)
}
