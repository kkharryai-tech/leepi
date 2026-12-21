'use client'

interface WorkflowTierGateProps {
    vertical: string
    userTier: string
}

const VERTICAL_LABELS: Record<string, string> = {
    healthcare: 'Healthcare',
    real_estate: 'Real Estate',
    student: 'Student',
    personal: 'Personal',
    research: 'Research',
}

export function WorkflowTierGate({ vertical, userTier }: WorkflowTierGateProps) {
    const label = VERTICAL_LABELS[vertical] || vertical

    return (
        <div className="flex flex-col items-center justify-center p-8 rounded-lg border border-dashed border-border bg-muted">
            <p className="text-sm text-muted-foreground">
                Upgrade to Pro to unlock {label} workflows
            </p>
            <a
                href="/settings"
                className="mt-3 px-4 py-2 text-sm font-medium bg-primary text-primary-foreground rounded-lg hover:bg-primary/90 transition-colors inline-block"
            >
                Upgrade Plan
            </a>
        </div>
    )
}
