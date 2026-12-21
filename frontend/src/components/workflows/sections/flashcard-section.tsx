'use client'

import React, { useState } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { ChevronLeft, ChevronRight, RotateCcw } from 'lucide-react'
import type { SectionProps, FlashcardData } from './types'

/**
 * Renders interactive flip-able flashcards with navigation.
 * Used for study flashcard workflows in the education vertical.
 */
export const FlashcardSection = React.memo(function FlashcardSection({ section }: SectionProps) {
    const data = section.data as FlashcardData
    const cards = data.cards || []
    const [currentIndex, setCurrentIndex] = useState(0)
    const [flipped, setFlipped] = useState(false)

    if (cards.length === 0) return null

    const card = cards[currentIndex]

    const handlePrev = () => {
        setCurrentIndex(i => Math.max(0, i - 1))
        setFlipped(false)
    }
    const handleNext = () => {
        setCurrentIndex(i => Math.min(cards.length - 1, i + 1))
        setFlipped(false)
    }

    return (
        <Card>
            <CardHeader className="pb-2">
                <div className="flex items-center justify-between">
                    <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
                    <span className="text-xs text-muted-foreground">
                        {currentIndex + 1} / {cards.length}
                    </span>
                </div>
            </CardHeader>
            <CardContent>
                {/* Flashcard with flip animation */}
                <div
                    className="relative cursor-pointer perspective-1000"
                    onClick={() => setFlipped(f => !f)}
                    role="button"
                    tabIndex={0}
                    aria-label={flipped ? 'Show question' : 'Show answer'}
                    onKeyDown={e => e.key === 'Enter' && setFlipped(f => !f)}
                >
                    <div className={`rounded-lg border-2 border-border p-6 min-h-[160px] flex flex-col justify-center items-center text-center transition-all duration-300 ${
                        flipped ? 'bg-primary/5 border-primary/30' : 'bg-muted/30'
                    }`}>
                        {card.topic && (
                            <span className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground mb-2">
                                {card.topic}
                                {card.difficulty && ` · ${card.difficulty}`}
                            </span>
                        )}
                        <p className="text-sm font-medium text-foreground">
                            {flipped ? card.answer : card.question}
                        </p>
                        <p className="text-[10px] text-muted-foreground mt-3">
                            {flipped ? 'Click to see question' : 'Click to reveal answer'}
                        </p>
                    </div>
                </div>

                {/* Navigation controls */}
                <div className="flex items-center justify-between mt-3">
                    <button
                        onClick={handlePrev}
                        disabled={currentIndex === 0}
                        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground disabled:opacity-30 disabled:cursor-not-allowed"
                    >
                        <ChevronLeft className="h-4 w-4" /> Previous
                    </button>
                    <button
                        onClick={() => setFlipped(false)}
                        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
                    >
                        <RotateCcw className="h-3.5 w-3.5" /> Reset
                    </button>
                    <button
                        onClick={handleNext}
                        disabled={currentIndex === cards.length - 1}
                        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground disabled:opacity-30 disabled:cursor-not-allowed"
                    >
                        Next <ChevronRight className="h-4 w-4" />
                    </button>
                </div>
            </CardContent>
        </Card>
    )
})
