/**
 * Clean a document title for display.
 *
 * Strips trailing hex hash suffixes (e.g., _5b75b12a),
 * replaces underscores with spaces, and title-cases the result.
 *
 * @param title - Raw document title (typically from filename stem)
 * @returns Human-readable title
 */
export function cleanDocumentTitle(title: string): string {
    if (!title) return title

    let cleaned = title
        // Strip trailing hex hash suffix (8+ hex chars after _ or -)
        .replace(/[_-][a-f0-9]{8,}$/i, '')
        .trim()

    if (!cleaned) return title

    // Only replace separators if title looks like a file stem (no spaces)
    if (!cleaned.includes(' ')) {
        cleaned = cleaned
            .replace(/_/g, ' ')
            .replace(/-/g, ' ')
            .replace(/\s+/g, ' ')
            .trim()
    }

    // Fallback to original if stripping left nothing useful
    if (!cleaned) return title

    // Title case: capitalize first letter of each word
    return cleaned.replace(/\b\w/g, c => c.toUpperCase())
}
