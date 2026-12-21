/**
 * Rotating placeholder hook — cycles through example prompts with a timer.
 * Used by ChatInput studio variant to show diverse use-case hints.
 *
 * @param enabled - When false, timer is inactive (no interval running). Default: true.
 */
import { useState, useEffect } from 'react'

const PLACEHOLDERS = [
    'Extract key dates and generate a timeline...',
    'Summarize my document and extract key findings...',
    'Compare these contracts and flag differences...',
    'Create flashcards from my lecture notes...',
    'Analyze this invoice and extract line items...',
    'Generate a compliance checklist for this policy...',
]

const ROTATION_INTERVAL = 3500

export function useRotatingPlaceholder(enabled = true): string {
    const [index, setIndex] = useState(0)

    useEffect(() => {
        if (!enabled) return
        const timer = setInterval(() => {
            setIndex((prev) => (prev + 1) % PLACEHOLDERS.length)
        }, ROTATION_INTERVAL)
        return () => clearInterval(timer)
    }, [enabled])

    return PLACEHOLDERS[index]
}

export { PLACEHOLDERS, ROTATION_INTERVAL }
