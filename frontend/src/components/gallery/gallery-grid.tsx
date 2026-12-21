'use client'

import { useEffect, useState, useCallback } from 'react'
import { workflowApi, type GalleryItemResponse } from '@/lib/workflow-api'
import { GalleryCard } from './gallery-card'
import { StaggerContainer, StaggerItem } from '@/components/marketing/fade-in'
import { Loader2 } from 'lucide-react'

type SortOption = 'trending' | 'newest'

export function GalleryGrid() {
    const [items, setItems] = useState<GalleryItemResponse[]>([])
    const [total, setTotal] = useState(0)
    const [loading, setLoading] = useState(true)
    const [loadingMore, setLoadingMore] = useState(false)
    const [verticals, setVerticals] = useState<string[]>([])
    const [selectedVertical, setSelectedVertical] = useState<string | undefined>()
    const [sort, setSort] = useState<SortOption>('trending')
    const [offset, setOffset] = useState(0)

    const PAGE_SIZE = 24

    const fetchItems = useCallback(async (reset = false) => {
        const currentOffset = reset ? 0 : offset
        if (reset) setLoading(true)
        else setLoadingMore(true)

        try {
            const data = await workflowApi.getGalleryItems({
                offset: currentOffset,
                limit: PAGE_SIZE,
                sort,
                vertical: selectedVertical,
            })
            if (reset) {
                setItems(data.items)
            } else {
                setItems(prev => [...prev, ...data.items])
            }
            setTotal(data.total)
            setOffset(currentOffset + PAGE_SIZE)
        } catch {
            // Gallery fetch failed silently
        } finally {
            setLoading(false)
            setLoadingMore(false)
        }
    }, [sort, selectedVertical, offset])

    useEffect(() => {
        workflowApi.getGalleryVerticals().then(setVerticals).catch(() => {})
    }, [])

    useEffect(() => {
        setOffset(0)
        fetchItems(true)
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [sort, selectedVertical])

    const hasMore = items.length < total

    return (
        <div className="space-y-6">
            {/* Filters */}
            <div className="flex flex-wrap items-center gap-2">
                {/* Sort toggle */}
                <div className="flex items-center gap-1 p-1 rounded-lg bg-muted/50">
                    {(['trending', 'newest'] as const).map((s) => (
                        <button
                            key={s}
                            onClick={() => setSort(s)}
                            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors
                                ${sort === s
                                    ? 'bg-background text-foreground shadow-sm'
                                    : 'text-muted-foreground hover:text-foreground'
                                }`}
                        >
                            {s === 'trending' ? 'Trending' : 'Newest'}
                        </button>
                    ))}
                </div>

                {/* Vertical filters */}
                {verticals.length > 0 && (
                    <>
                        <div className="w-px h-6 bg-border" />
                        <button
                            onClick={() => setSelectedVertical(undefined)}
                            className={`px-3 py-1.5 rounded-full text-xs font-medium transition-colors
                                ${!selectedVertical
                                    ? 'bg-primary/10 text-primary'
                                    : 'text-muted-foreground hover:text-foreground hover:bg-muted/50'
                                }`}
                        >
                            All
                        </button>
                        {verticals.map((v) => (
                            <button
                                key={v}
                                onClick={() => setSelectedVertical(v)}
                                className={`px-3 py-1.5 rounded-full text-xs font-medium transition-colors capitalize
                                    ${selectedVertical === v
                                        ? 'bg-primary/10 text-primary'
                                        : 'text-muted-foreground hover:text-foreground hover:bg-muted/50'
                                    }`}
                            >
                                {v}
                            </button>
                        ))}
                    </>
                )}
            </div>

            {/* Grid */}
            {loading ? (
                <div className="flex items-center justify-center py-20">
                    <Loader2 className="w-6 h-6 animate-spin text-muted-foreground" />
                </div>
            ) : items.length === 0 ? (
                <div className="text-center py-20 space-y-3">
                    <p className="text-muted-foreground">No nano-apps in the gallery yet</p>
                    <a
                        href="/register?utm_source=gallery&utm_medium=empty"
                        className="inline-flex items-center gap-2 bg-primary text-primary-foreground
                            px-6 py-2.5 rounded-xl text-sm font-medium hover:bg-primary/90 transition-colors"
                    >
                        Be the first to share yours
                    </a>
                </div>
            ) : (
                <StaggerContainer>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
                        {items.map((item) => (
                            <StaggerItem key={item.shareToken}>
                                <GalleryCard item={item} />
                            </StaggerItem>
                        ))}
                    </div>
                </StaggerContainer>
            )}

            {/* Load More */}
            {hasMore && !loading && (
                <div className="text-center pt-4">
                    <button
                        onClick={() => fetchItems(false)}
                        disabled={loadingMore}
                        className="inline-flex items-center gap-2 px-6 py-2.5 rounded-xl border border-border
                            text-sm font-medium text-foreground hover:bg-accent/50 transition-colors
                            disabled:opacity-50"
                    >
                        {loadingMore ? (
                            <Loader2 className="w-4 h-4 animate-spin" />
                        ) : null}
                        Load More ({total - items.length} remaining)
                    </button>
                </div>
            )}
        </div>
    )
}
