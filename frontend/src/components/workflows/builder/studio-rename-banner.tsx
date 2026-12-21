/**
 * StudioRenameBanner — One-time info bar for the Workflows → Studio rename.
 *
 * Shows once, dismissed via localStorage. Appears above the builder landing hero.
 */

'use client'

import { useState, useEffect } from 'react'
import { X } from 'lucide-react'

const STORAGE_KEY = 'leepi:studio-banner-dismissed'

export function StudioRenameBanner() {
    const [visible, setVisible] = useState(false)

    useEffect(() => {
        const dismissed = localStorage.getItem(STORAGE_KEY)
        if (!dismissed) setVisible(true)
    }, [])

    if (!visible) return null

    const handleDismiss = () => {
        localStorage.setItem(STORAGE_KEY, '1')
        setVisible(false)
    }

    return (
        <div className="w-full flex items-center justify-center gap-2 px-4 py-2 bg-primary/5 border-b border-primary/10 text-xs text-muted-foreground">
            <span>Workflows is now <strong className="text-foreground">Studio</strong> — same features, clearer name.</span>
            <button
                onClick={handleDismiss}
                className="p-0.5 rounded hover:bg-muted transition-colors ml-1"
                aria-label="Dismiss banner"
            >
                <X className="w-3.5 h-3.5" />
            </button>
        </div>
    )
}
