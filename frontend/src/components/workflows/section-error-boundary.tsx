'use client'

import React from 'react'

interface SectionErrorBoundaryProps {
    sectionId: string
    children: React.ReactNode
}

interface SectionErrorBoundaryState {
    hasError: boolean
    error: Error | null
}

/**
 * Per-section error boundary for the SmartCardRenderer.
 *
 * If a single section component crashes during render (e.g. due to
 * malformed data from the LLM), this boundary catches the error and
 * displays a subtle fallback message instead of crashing the entire
 * output. Other sections continue rendering normally.
 */
export class SectionErrorBoundary extends React.Component<
    SectionErrorBoundaryProps,
    SectionErrorBoundaryState
> {
    constructor(props: SectionErrorBoundaryProps) {
        super(props)
        this.state = { hasError: false, error: null }
    }

    static getDerivedStateFromError(error: Error): SectionErrorBoundaryState {
        return { hasError: true, error }
    }

    render() {
        if (this.state.hasError) {
            return (
                <div className="rounded-md border border-dashed border-border p-3 bg-muted/30">
                    <p className="text-xs text-muted-foreground">
                        Section &ldquo;{this.props.sectionId}&rdquo; could not be rendered.
                    </p>
                </div>
            )
        }
        return this.props.children
    }
}
