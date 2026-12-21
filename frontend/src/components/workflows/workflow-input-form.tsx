'use client'

import { useState } from 'react'

interface WorkflowInputFormProps {
    onSubmit: (query: string, documentIds: string[]) => void
    disabled?: boolean
    documents?: { id: string; title: string }[]
    onIngestUrl?: (url: string) => void
    urlIngesting?: boolean
}

export function WorkflowInputForm({
    onSubmit,
    disabled,
    documents = [],
    onIngestUrl,
    urlIngesting,
}: WorkflowInputFormProps) {
    const [query, setQuery] = useState('')
    const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
    const [urlInput, setUrlInput] = useState('')

    const handleSubmit = (e: React.FormEvent) => {
        e.preventDefault()
        if (!query.trim()) return
        onSubmit(query, selectedDocIds)
    }

    const handleAddUrl = () => {
        if (!urlInput.trim() || !onIngestUrl) return
        onIngestUrl(urlInput.trim())
        setUrlInput('')
    }

    const toggleDocSelection = (docId: string) => {
        setSelectedDocIds(prev =>
            prev.includes(docId)
                ? prev.filter(id => id !== docId)
                : [...prev, docId]
        )
    }

    const selectAll = () => {
        setSelectedDocIds(documents.map(d => d.id))
    }

    const clearAll = () => {
        setSelectedDocIds([])
    }

    return (
        <form onSubmit={handleSubmit} className="space-y-4">
            {/* URL input */}
            {onIngestUrl && (
                <div className="space-y-1.5">
                    <label className="text-sm font-medium text-foreground">
                        Add URL or YouTube link
                    </label>
                    <div className="flex gap-2">
                        <input
                            type="url"
                            value={urlInput}
                            onChange={e => setUrlInput(e.target.value)}
                            placeholder="https:// paste a URL or YouTube link"
                            disabled={disabled || urlIngesting}
                            className="flex-1 px-3 py-2 text-sm rounded-md border border-border bg-background disabled:opacity-50"
                        />
                        <button
                            type="button"
                            onClick={handleAddUrl}
                            disabled={disabled || urlIngesting || !urlInput.trim()}
                            className="px-3 py-2 text-sm font-medium text-primary border border-primary/30 rounded-lg hover:bg-primary/10 disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap"
                        >
                            {urlIngesting ? 'Ingesting...' : 'Add URL'}
                        </button>
                    </div>
                </div>
            )}

            {/* Document selection */}
            {documents.length > 0 ? (
                <div className="space-y-2">
                    <div className="flex items-center justify-between">
                        <label className="text-sm font-medium text-foreground">
                            Select documents ({selectedDocIds.length}/{documents.length})
                        </label>
                        <div className="flex gap-2">
                            <button
                                type="button"
                                onClick={selectAll}
                                className="text-xs text-primary hover:text-primary/80"
                            >
                                Select all
                            </button>
                            <button
                                type="button"
                                onClick={clearAll}
                                className="text-xs text-muted-foreground hover:text-foreground"
                            >
                                Clear
                            </button>
                        </div>
                    </div>
                    <div
                        className="max-h-48 overflow-y-auto space-y-1 border border-border rounded-md p-2"
                        role="listbox"
                        aria-label="Select documents"
                    >
                        {documents.map(doc => (
                            <label
                                key={doc.id}
                                className="flex items-center gap-2 text-sm cursor-pointer p-1.5 rounded hover:bg-muted"
                            >
                                <input
                                    type="checkbox"
                                    checked={selectedDocIds.includes(doc.id)}
                                    onChange={() => toggleDocSelection(doc.id)}
                                    className="rounded border-border"
                                />
                                <span className="truncate">{doc.title}</span>
                            </label>
                        ))}
                    </div>
                </div>
            ) : (
                <div className="p-3 rounded-md bg-muted text-sm text-muted-foreground">
                    No documents available. Upload documents first or add a URL above.
                </div>
            )}

            {/* Query input */}
            <div>
                <label className="text-sm font-medium text-foreground mb-1 block">
                    Query
                </label>
                <textarea
                    value={query}
                    onChange={e => setQuery(e.target.value)}
                    placeholder="What would you like to analyze?"
                    aria-label="Query input"
                    rows={3}
                    className="w-full px-3 py-2 text-sm rounded-md border border-border bg-background resize-none"
                />
            </div>

            {/* Submit */}
            <button
                type="submit"
                disabled={disabled || !query.trim()}
                className="px-4 py-2 text-sm font-medium bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
                Execute Workflow
            </button>
        </form>
    )
}
