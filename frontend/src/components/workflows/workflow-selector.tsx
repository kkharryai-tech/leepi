'use client'

import { useState } from 'react'
import { cn } from '@/lib/utils'
import type { WorkflowInfo, VerticalWithWorkflows } from '@/lib/workflow-api'
import { WorkflowTierGate } from './workflow-tier-gate'

interface WorkflowSelectorProps {
    verticals: VerticalWithWorkflows[]
    onSelectWorkflow: (workflow: WorkflowInfo, vertical: string) => void
    userTier?: string
    allowedVerticals?: string[]
}

const VERTICAL_LABELS: Record<string, string> = {
    healthcare: 'Healthcare',
    real_estate: 'Real Estate',
    student: 'Student',
    personal: 'Personal',
    research: 'Research',
}

export function WorkflowSelector({
    verticals,
    onSelectWorkflow,
    userTier = 'free',
    allowedVerticals,
}: WorkflowSelectorProps) {
    const [activeVertical, setActiveVertical] = useState<string>(
        verticals[0]?.vertical || ''
    )

    const activeGroup = verticals.find(v => v.vertical === activeVertical)
    const isLocked = allowedVerticals && !allowedVerticals.includes(activeVertical)

    return (
        <div className="space-y-6">
            {/* Vertical tabs */}
            <div className="flex gap-2 border-b border-border" role="tablist">
                {verticals.map(({ vertical }) => (
                    <button
                        key={vertical}
                        role="tab"
                        aria-selected={vertical === activeVertical}
                        onClick={() => setActiveVertical(vertical)}
                        className={cn(
                            'px-4 py-2 text-sm font-medium border-b-2 transition-colors',
                            vertical === activeVertical
                                ? 'border-primary text-primary'
                                : 'border-transparent text-muted-foreground hover:text-foreground'
                        )}
                    >
                        {VERTICAL_LABELS[vertical] || vertical}
                    </button>
                ))}
            </div>

            {/* Workflow cards or tier gate */}
            {isLocked ? (
                <WorkflowTierGate vertical={activeVertical} userTier={userTier} />
            ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {activeGroup?.workflows.map((workflow) => (
                        <button
                            key={workflow.name}
                            onClick={() => onSelectWorkflow(workflow, activeVertical)}
                            className="p-4 text-left rounded-lg border border-border bg-card shadow-sm hover:border-primary/50 hover-lift transition-colors"
                        >
                            <h3 className="font-medium text-foreground">
                                {workflow.name.replace(/_/g, ' ')}
                            </h3>
                            <p className="mt-1 text-sm text-muted-foreground">
                                {workflow.description}
                            </p>
                        </button>
                    ))}
                    {(!activeGroup || activeGroup.workflows.length === 0) && (
                        <p className="text-sm text-muted-foreground col-span-full">
                            No workflows available for this vertical.
                        </p>
                    )}
                </div>
            )}
        </div>
    )
}
