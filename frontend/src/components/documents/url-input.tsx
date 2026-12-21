'use client'

import { useState } from 'react'

interface UrlInputProps {
    onIngested: (url: string) => void
    disabled?: boolean
    loading?: boolean
}

export function UrlInput({ onIngested, disabled, loading }: UrlInputProps) {
    const [url, setUrl] = useState('')

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault()
        if (!url.trim()) return
        onIngested(url.trim())
        setUrl('')
    }

    return (
        <form onSubmit={handleSubmit} className="flex gap-2">
            <input
                type="url"
                value={url}
                onChange={e => setUrl(e.target.value)}
                placeholder="https:// paste a URL or YouTube link"
                disabled={disabled || loading}
                className="flex-1 px-3 py-2 text-sm rounded-md border border-border bg-background disabled:opacity-50"
            />
            <button
                type="submit"
                disabled={disabled || loading || !url.trim()}
                className="px-4 py-2 text-sm font-medium bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap"
            >
                {loading ? 'Ingesting...' : 'Ingest URL'}
            </button>
        </form>
    )
}
