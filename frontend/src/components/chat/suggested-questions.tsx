/**
 * Suggested Questions — clickable pills shown below low-confidence answers.
 *
 * Renders a list of follow-up questions the user can click to auto-send.
 */

import { Lightbulb } from 'lucide-react'
import { cn } from '@/lib/utils'

interface SuggestedQuestionsProps {
    questions: string[]
    /** Called when user clicks a suggestion */
    onSelect: (question: string) => void
    className?: string
}

export function SuggestedQuestions({
    questions,
    onSelect,
    className,
}: SuggestedQuestionsProps) {
    if (questions.length === 0) return null

    return (
        <div className={cn("mt-3 pt-3 border-t border-border/50", className)}>
            <div className="flex items-center gap-1.5 mb-2">
                <Lightbulb className="w-3 h-3 text-amber-500" />
                <span className="text-[11px] font-medium text-muted-foreground">
                    Try asking
                </span>
            </div>
            <div className="flex flex-wrap gap-1.5">
                {questions.slice(0, 3).map((question) => (
                    <button
                        key={question}
                        onClick={() => onSelect(question)}
                        className="text-left text-xs px-2.5 py-1.5 rounded-lg border border-border bg-secondary/50 text-muted-foreground hover:text-foreground hover:bg-secondary hover:border-primary/30 transition-all"
                    >
                        {question}
                    </button>
                ))}
            </div>
        </div>
    )
}
