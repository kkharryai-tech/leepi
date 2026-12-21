/**
 * useHotkey — Lightweight keyboard shortcut hook.
 *
 * `key` format: "mod+shift+s", "mod+enter", "mod+u"
 * `mod` maps to ⌘ on Mac, Ctrl on Windows/Linux.
 */

import { useEffect, useCallback, useRef } from 'react'

const isMac = typeof navigator !== 'undefined' && /Mac|iPod|iPhone|iPad/.test(navigator.platform)

export function useHotkey(key: string, callback: () => void, enabled = true) {
    const cbRef = useRef(callback)
    cbRef.current = callback

    const parts = key.toLowerCase().split('+')
    const needsMod = parts.includes('mod')
    const needsShift = parts.includes('shift')
    const targetKey = parts.filter(p => p !== 'mod' && p !== 'shift')[0]

    const handler = useCallback((e: KeyboardEvent) => {
        const modPressed = isMac ? e.metaKey : e.ctrlKey
        if (needsMod && !modPressed) return
        if (needsShift && !e.shiftKey) return
        if (!needsShift && e.shiftKey) return
        if (e.key.toLowerCase() !== targetKey) return

        e.preventDefault()
        cbRef.current()
    }, [needsMod, needsShift, targetKey])

    useEffect(() => {
        if (!enabled) return
        window.addEventListener('keydown', handler)
        return () => window.removeEventListener('keydown', handler)
    }, [handler, enabled])
}

/** Format a shortcut string for display: "mod+shift+s" → "⌘⇧S" or "Ctrl+⇧+S" */
export function formatShortcut(key: string): string {
    const parts = key.toLowerCase().split('+')
    const tokens: string[] = []

    for (const p of parts) {
        if (p === 'mod') tokens.push(isMac ? '⌘' : '⌃')
        else if (p === 'shift') tokens.push('⇧')
        else if (p === 'enter') tokens.push('↵')
        else tokens.push(p.toUpperCase())
    }

    return tokens.join('+')
}
