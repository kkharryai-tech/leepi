import { renderHook } from '@testing-library/react'
import { useHotkey, formatShortcut } from '../use-hotkey'

// JSDOM has empty navigator.platform → isMac=false → mod=ctrlKey
describe('useHotkey', () => {
    it('fires callback on matching key combo', () => {
        const cb = vi.fn()
        renderHook(() => useHotkey('mod+shift+s', cb))

        window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, shiftKey: true }))
        expect(cb).toHaveBeenCalledTimes(1)
    })

    it('does not fire when enabled is false', () => {
        const cb = vi.fn()
        renderHook(() => useHotkey('mod+shift+s', cb, false))

        window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, shiftKey: true }))
        expect(cb).not.toHaveBeenCalled()
    })

    it('handles mod+enter', () => {
        const cb = vi.fn()
        renderHook(() => useHotkey('mod+enter', cb))

        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', ctrlKey: true }))
        expect(cb).toHaveBeenCalledTimes(1)
    })

    it('does not fire on partial match', () => {
        const cb = vi.fn()
        renderHook(() => useHotkey('mod+shift+s', cb))

        // Only ctrl+s (missing shift)
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true }))
        expect(cb).not.toHaveBeenCalled()
    })

    it('cleans up listener on unmount', () => {
        const cb = vi.fn()
        const { unmount } = renderHook(() => useHotkey('mod+shift+s', cb))
        unmount()

        window.dispatchEvent(new KeyboardEvent('keydown', { key: 's', ctrlKey: true, shiftKey: true }))
        expect(cb).not.toHaveBeenCalled()
    })

    it('formats shortcut label for display', () => {
        // In JSDOM, isMac=false → ⌃
        const label = formatShortcut('mod+shift+s')
        expect(label).toBe('⌃+⇧+S')
    })

    it('handles mod+u shortcut', () => {
        const cb = vi.fn()
        renderHook(() => useHotkey('mod+u', cb))

        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'u', ctrlKey: true }))
        expect(cb).toHaveBeenCalledTimes(1)
    })
})
