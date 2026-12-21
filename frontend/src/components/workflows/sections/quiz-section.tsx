'use client'

import React, { useState, useCallback } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { CheckCircle2, XCircle, Lightbulb, Trophy, RotateCcw } from 'lucide-react'
import type { SectionProps, QuizData } from './types'

/**
 * Renders interactive multiple-choice quiz questions with answer reveal.
 * Includes score tracking and a reset button.
 */
export const QuizSection = React.memo(function QuizSection({ section }: SectionProps) {
    const data = section.data as QuizData
    const questions = data.questions || []
    const [answers, setAnswers] = useState<Record<number, string>>({})
    const [revealed, setRevealed] = useState<Record<number, boolean>>({})

    const handleSelect = useCallback((qId: number, choice: string) => {
        if (revealed[qId]) return
        setAnswers(prev => ({ ...prev, [qId]: choice }))
    }, [revealed])

    const handleReveal = useCallback((qId: number) => {
        setRevealed(prev => ({ ...prev, [qId]: true }))
    }, [])

    const handleReset = useCallback(() => {
        setAnswers({})
        setRevealed({})
    }, [])

    // Normalize correct_answer for comparison (handle "A.", "a", " A " etc)
    const normalize = (val: string) => val?.trim().replace(/\.$/, '').toUpperCase() || ''

    const totalRevealed = Object.keys(revealed).length
    const correctCount = questions.filter((q, i) =>
        revealed[i] && normalize(answers[i] || '') === normalize(q.correct_answer)
    ).length

    return (
        <Card>
            <CardHeader className="pb-3">
                <div className="flex items-center justify-between">
                    <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
                    <div className="flex items-center gap-2">
                        {totalRevealed > 0 && (
                            <span className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground bg-muted px-2 py-1 rounded-md">
                                <Trophy size={12} className="text-amber-500" />
                                {correctCount}/{totalRevealed}
                            </span>
                        )}
                        {totalRevealed > 0 && (
                            <button
                                onClick={handleReset}
                                className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
                            >
                                <RotateCcw size={11} />
                                Reset
                            </button>
                        )}
                    </div>
                </div>
            </CardHeader>
            <CardContent>
                <div className="space-y-5">
                    {questions.map((q, i) => {
                        // Use array index as state key to avoid ID collisions across sections
                        const stateKey = i
                        const selected = answers[stateKey]
                        const isRevealed = revealed[stateKey]
                        const isCorrect = selected != null && normalize(selected) === normalize(q.correct_answer)

                        return (
                            <div key={stateKey} className="space-y-2.5">
                                <p className="text-sm font-medium text-foreground flex items-start gap-2">
                                    <span className="text-muted-foreground/70 text-xs font-semibold bg-muted w-6 h-6 rounded-full flex items-center justify-center shrink-0 mt-0.5">
                                        {i + 1}
                                    </span>
                                    <span>{q.question}</span>
                                </p>

                                {/* Choices */}
                                <div className="grid gap-1.5 ml-8">
                                    {Object.entries(q.choices || {}).map(([key, text]) => {
                                        const isSelected = selected === key
                                        const isAnswer = normalize(q.correct_answer) === key
                                        let choiceClass = 'border-border/60 hover:border-primary/40 hover:bg-primary/5'
                                        let iconEl: React.ReactNode = null

                                        if (isRevealed) {
                                            if (isAnswer) {
                                                choiceClass = 'border-green-500/70 bg-green-500/10'
                                                iconEl = <CheckCircle2 className="h-4 w-4 text-green-500 shrink-0" />
                                            } else if (isSelected) {
                                                choiceClass = 'border-red-500/70 bg-red-500/10'
                                                iconEl = <XCircle className="h-4 w-4 text-red-500 shrink-0" />
                                            } else {
                                                choiceClass = 'border-border/30 opacity-40'
                                            }
                                        } else if (isSelected) {
                                            choiceClass = 'border-primary bg-primary/10 ring-1 ring-primary/20'
                                        }

                                        return (
                                            <button
                                                key={key}
                                                onClick={() => handleSelect(stateKey, key)}
                                                disabled={isRevealed}
                                                className={`flex items-center gap-2.5 text-left text-sm px-3 py-2.5 rounded-lg border transition-all ${choiceClass} disabled:cursor-default`}
                                            >
                                                <span className={`font-semibold w-5 shrink-0 text-xs ${
                                                    isRevealed && isAnswer ? 'text-green-600 dark:text-green-400'
                                                    : isRevealed && isSelected ? 'text-red-600 dark:text-red-400'
                                                    : isSelected ? 'text-primary'
                                                    : 'text-muted-foreground'
                                                }`}>{key}</span>
                                                <span className="flex-1">{text}</span>
                                                {iconEl}
                                            </button>
                                        )
                                    })}
                                </div>

                                {/* Check answer button */}
                                {selected && !isRevealed && (
                                    <div className="ml-8">
                                        <button
                                            onClick={() => handleReveal(stateKey)}
                                            className="text-xs font-semibold text-primary hover:text-primary/80 transition-colors px-3 py-1.5 rounded-md bg-primary/10 hover:bg-primary/15"
                                        >
                                            Check Answer
                                        </button>
                                    </div>
                                )}

                                {/* Result + Explanation */}
                                {isRevealed && (
                                    <div className={`ml-8 p-3 rounded-lg text-xs ${
                                        isCorrect
                                            ? 'bg-green-500/10 border border-green-500/20'
                                            : 'bg-amber-500/10 border border-amber-500/20'
                                    }`}>
                                        <div className="flex items-center gap-1.5 font-semibold mb-1">
                                            {isCorrect ? (
                                                <>
                                                    <CheckCircle2 size={13} className="text-green-500" />
                                                    <span className="text-green-700 dark:text-green-400">Correct!</span>
                                                </>
                                            ) : (
                                                <>
                                                    <Lightbulb size={13} className="text-amber-500" />
                                                    <span className="text-amber-700 dark:text-amber-400">
                                                        Correct answer: {q.correct_answer}
                                                    </span>
                                                </>
                                            )}
                                        </div>
                                        {q.explanation && (
                                            <p className="text-muted-foreground leading-relaxed">{q.explanation}</p>
                                        )}
                                    </div>
                                )}
                            </div>
                        )
                    })}
                </div>
            </CardContent>
        </Card>
    )
})
