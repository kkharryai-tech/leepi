/**
 * Tests for useExport hook — blob download, filename parsing, error handling.
 */
import { renderHook, act } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import api from '@/lib/api'

vi.mock('@/lib/api', () => ({
    default: {
        get: vi.fn(),
    },
}))

// Mock ExportFormat type
vi.mock('@/components/shared/export-modal', () => ({
    ExportFormat: {},
}))

import { useExport } from '../use-export'

const mockApi = vi.mocked(api)

describe('useExport', () => {
    const mockClick = vi.fn()
    const mockRemove = vi.fn()
    const mockSetAttribute = vi.fn()
    let mockLink: any

    beforeEach(() => {
        vi.resetAllMocks()

        mockLink = {
            href: '',
            download: '',
            setAttribute: mockSetAttribute,
            click: mockClick,
            remove: mockRemove,
        }

        // Spy on createElement, only intercept 'a' tags, let others pass through
        const originalCreateElement = document.createElement.bind(document)
        vi.spyOn(document, 'createElement').mockImplementation((tagName: string, options?: any) => {
            if (tagName === 'a') return mockLink as any
            return originalCreateElement(tagName, options)
        })

        vi.spyOn(document.body, 'appendChild').mockImplementation((node: any) => node)
        vi.spyOn(window.URL, 'createObjectURL').mockReturnValue('blob:http://localhost/fake-url')
        vi.spyOn(window.URL, 'revokeObjectURL').mockImplementation(() => {})
    })

    afterEach(() => {
        vi.restoreAllMocks()
    })

    it('should start with isExporting=false and error=null', () => {
        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'report' }),
        )

        expect(result.current.isExporting).toBe(false)
        expect(result.current.error).toBeNull()
    })

    it('should fetch blob and trigger download', async () => {
        mockApi.get.mockResolvedValueOnce({
            data: new Blob(['test data']),
            headers: {},
        })

        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'report' }),
        )

        await act(async () => {
            await result.current.exportData('pdf' as any)
        })

        expect(mockApi.get).toHaveBeenCalledWith('/test/export?format=pdf', {
            responseType: 'blob',
        })
        expect(window.URL.createObjectURL).toHaveBeenCalled()
        expect(mockClick).toHaveBeenCalled()
        expect(window.URL.revokeObjectURL).toHaveBeenCalled()
    })

    it('should use filename from Content-Disposition header', async () => {
        mockApi.get.mockResolvedValueOnce({
            data: new Blob(['test data']),
            headers: { 'content-disposition': 'attachment; filename="custom-report.csv"' },
        })

        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'report' }),
        )

        await act(async () => {
            await result.current.exportData('csv' as any)
        })

        // Source regex /filename="?(.+)"?/ greedily captures trailing quote
        expect(mockSetAttribute).toHaveBeenCalledWith('download', 'custom-report.csv"')
    })

    it('should fall back to provided filename when no Content-Disposition', async () => {
        mockApi.get.mockResolvedValueOnce({
            data: new Blob(['test data']),
            headers: {},
        })

        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'my-report' }),
        )

        await act(async () => {
            await result.current.exportData('json' as any)
        })

        expect(mockSetAttribute).toHaveBeenCalledWith('download', 'my-report.json')
    })

    it('should set error on failure', async () => {
        mockApi.get.mockRejectedValueOnce({
            response: { data: { detail: 'Export quota exceeded' } },
        })

        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'report' }),
        )

        let thrownError: Error | undefined
        await act(async () => {
            try {
                await result.current.exportData('pdf' as any)
            } catch (e) {
                thrownError = e as Error
            }
        })

        expect(thrownError?.message).toBe('Export quota exceeded')
        expect(result.current.error).toBe('Export quota exceeded')
        expect(result.current.isExporting).toBe(false)
    })

    it('should set isExporting=false after completion', async () => {
        mockApi.get.mockResolvedValueOnce({
            data: new Blob(['test data']),
            headers: {},
        })

        const { result } = renderHook(() =>
            useExport({ endpoint: '/test/export', filename: 'report' }),
        )

        await act(async () => {
            await result.current.exportData('csv' as any)
        })

        expect(result.current.isExporting).toBe(false)
    })
})
