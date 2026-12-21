export interface SourceAttribution {
    type: 'document' | 'web'
    title: string
    url?: string
    snippet?: string
    documentId?: string
    pageNumber?: number
    relevanceScore?: number
}
