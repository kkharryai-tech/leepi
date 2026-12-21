import '@testing-library/jest-dom'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'

// ─── Global jsdom stubs (missing browser APIs) ───

// Clipboard API (not available in jsdom)
if (!navigator.clipboard) {
    Object.defineProperty(navigator, 'clipboard', {
        value: {
            writeText: vi.fn().mockResolvedValue(undefined),
            readText: vi.fn().mockResolvedValue(''),
        },
        writable: true,
        configurable: true,
    })
}

// URL.createObjectURL / revokeObjectURL (not available in jsdom)
if (typeof URL.createObjectURL !== 'function') {
    URL.createObjectURL = vi.fn(() => 'blob:http://localhost/mock-url')
}
if (typeof URL.revokeObjectURL !== 'function') {
    URL.revokeObjectURL = vi.fn()
}

// window.matchMedia (not available in jsdom, used by Radix/Tailwind)
if (typeof window.matchMedia !== 'function') {
    Object.defineProperty(window, 'matchMedia', {
        writable: true,
        value: vi.fn().mockImplementation((query: string) => ({
            matches: false,
            media: query,
            onchange: null,
            addListener: vi.fn(),
            removeListener: vi.fn(),
            addEventListener: vi.fn(),
            removeEventListener: vi.fn(),
            dispatchEvent: vi.fn(),
        })),
    })
}

// ResizeObserver (not available in jsdom, used by many UI libs + @floating-ui/dom)
if (typeof window.ResizeObserver !== 'function') {
    window.ResizeObserver = class ResizeObserver {
        observe() {}
        unobserve() {}
        disconnect() {}
    } as any
}

afterEach(() => {
    cleanup()
})
