'use client'

/**
 * SourcePicker — universal multi-source picker for agents.
 *
 * Renders Add URL / Add Files / Paste Text buttons based on agent's accepted_sources.
 * Each added source appears as a chip with type icon + label + remove button.
 */

import { useState, useRef } from 'react'
import { Youtube, Globe, FileText, Type, X, Plus, Link } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { AgentSource } from '@/lib/agent-api'
import { DocumentSelectorModal } from '@/components/chat/document-selector-modal'
import { useDocumentsQuery } from '@/hooks/queries/use-documents-queries'

interface SourcePickerProps {
    sources: AgentSource[]
    acceptedSources: string[]
    maxSources: number
    onAdd: (source: AgentSource) => void
    onRemove: (index: number) => void
}

function isYouTubeUrl(url: string): boolean {
    return /youtube\.com\/watch|youtu\.be\//.test(url)
}

function getSourceIcon(type: AgentSource['type']) {
    switch (type) {
        case 'youtube_url': return <Youtube size={12} className="shrink-0" />
        case 'web_url': return <Globe size={12} className="shrink-0" />
        case 'file': return <FileText size={12} className="shrink-0" />
        case 'text': return <Type size={12} className="shrink-0" />
    }
}

export function SourcePicker({ sources, acceptedSources, maxSources, onAdd, onRemove }: SourcePickerProps) {
    const [urlInput, setUrlInput] = useState('')
    const [textInput, setTextInput] = useState('')
    const [showUrlInput, setShowUrlInput] = useState(false)
    const [showTextInput, setShowTextInput] = useState(false)
    const [showFilePicker, setShowFilePicker] = useState(false)
    const urlRef = useRef<HTMLInputElement>(null)
    const { data: documents = [] } = useDocumentsQuery()

    const atMax = sources.length >= maxSources
    const accepts = new Set(acceptedSources)

    const addUrl = () => {
        const v = urlInput.trim()
        if (!v) return
        const type = isYouTubeUrl(v) ? 'youtube_url' : 'web_url'
        const label = isYouTubeUrl(v) ? `YouTube: ${v.slice(-11)}` : new URL(v).hostname
        onAdd({ type, value: v, label })
        setUrlInput('')
        setShowUrlInput(false)
    }

    const addText = () => {
        const v = textInput.trim()
        if (!v) return
        onAdd({ type: 'text', value: v, label: `Text (${v.slice(0, 30)}...)` })
        setTextInput('')
        setShowTextInput(false)
    }

    const handleFilesConfirm = (docIds: string[]) => {
        for (const id of docIds) {
            const doc = documents.find((d) => d.id === id)
            onAdd({ type: 'file', value: id, label: doc?.title || doc?.filename || id })
        }
    }

    return (
        <div className="space-y-2">
            {/* Source chips */}
            {sources.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                    {sources.map((s, i) => (
                        <div
                            key={i}
                            className="flex items-center gap-1.5 px-2 py-1 rounded-md bg-muted text-xs text-foreground max-w-[220px]"
                        >
                            {getSourceIcon(s.type)}
                            <span className="truncate">{s.label || s.value.slice(0, 40)}</span>
                            <button
                                onClick={() => onRemove(i)}
                                className="shrink-0 text-muted-foreground hover:text-foreground ml-0.5"
                                aria-label="Remove source"
                            >
                                <X size={10} />
                            </button>
                        </div>
                    ))}
                </div>
            )}

            {/* URL input inline */}
            {showUrlInput && (
                <div className="flex gap-2">
                    <input
                        ref={urlRef}
                        type="url"
                        value={urlInput}
                        onChange={(e) => setUrlInput(e.target.value)}
                        onKeyDown={(e) => {
                            if (e.key === 'Enter') addUrl()
                            if (e.key === 'Escape') setShowUrlInput(false)
                        }}
                        placeholder="https://youtube.com/watch?v=... or any URL"
                        className="flex-1 text-xs px-3 py-1.5 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary"
                        autoFocus
                    />
                    <button
                        onClick={addUrl}
                        disabled={!urlInput.trim()}
                        className="px-3 py-1.5 text-xs rounded-md bg-primary text-white disabled:opacity-40"
                    >
                        Add
                    </button>
                    <button
                        onClick={() => setShowUrlInput(false)}
                        className="px-2 py-1.5 text-xs rounded-md text-muted-foreground hover:bg-muted"
                    >
                        Cancel
                    </button>
                </div>
            )}

            {/* Text paste inline */}
            {showTextInput && (
                <div className="space-y-1.5">
                    <textarea
                        value={textInput}
                        onChange={(e) => setTextInput(e.target.value)}
                        placeholder="Paste or type your text here..."
                        rows={4}
                        className="w-full text-xs px-3 py-2 rounded-md border border-border bg-background focus:outline-none focus:ring-1 focus:ring-primary resize-none"
                        autoFocus
                    />
                    <div className="flex gap-2">
                        <button
                            onClick={addText}
                            disabled={!textInput.trim()}
                            className="px-3 py-1.5 text-xs rounded-md bg-primary text-white disabled:opacity-40"
                        >
                            Add
                        </button>
                        <button
                            onClick={() => setShowTextInput(false)}
                            className="px-2 py-1.5 text-xs rounded-md text-muted-foreground hover:bg-muted"
                        >
                            Cancel
                        </button>
                    </div>
                </div>
            )}

            {/* Add buttons */}
            {!atMax && !showUrlInput && !showTextInput && (
                <div className="flex flex-wrap gap-1.5">
                    {(accepts.has('youtube_url') || accepts.has('web_url')) && (
                        <button
                            onClick={() => {
                                setShowUrlInput(true)
                                setTimeout(() => urlRef.current?.focus(), 50)
                            }}
                            className={cn(
                                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors',
                                'border border-dashed border-border text-muted-foreground hover:border-primary hover:text-primary'
                            )}
                        >
                            <Link size={11} />
                            Add URL
                        </button>
                    )}
                    {accepts.has('file') && (
                        <button
                            onClick={() => setShowFilePicker(true)}
                            className={cn(
                                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors',
                                'border border-dashed border-border text-muted-foreground hover:border-primary hover:text-primary'
                            )}
                        >
                            <FileText size={11} />
                            Add Files
                        </button>
                    )}
                    {accepts.has('text') && (
                        <button
                            onClick={() => setShowTextInput(true)}
                            className={cn(
                                'flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors',
                                'border border-dashed border-border text-muted-foreground hover:border-primary hover:text-primary'
                            )}
                        >
                            <Plus size={11} />
                            Paste Text
                        </button>
                    )}
                </div>
            )}

            {atMax && (
                <p className="text-xs text-muted-foreground">Maximum {maxSources} sources reached.</p>
            )}

            <DocumentSelectorModal
                open={showFilePicker}
                onOpenChange={setShowFilePicker}
                onConfirm={handleFilesConfirm}
            />
        </div>
    )
}
