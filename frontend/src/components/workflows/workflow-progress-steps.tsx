'use client'

interface WorkflowProgressStepsProps {
    currentStep: number
    stepsTotal: number
    stepNames?: string[]
}

export function WorkflowProgressSteps({
    currentStep,
    stepsTotal,
    stepNames,
}: WorkflowProgressStepsProps) {
    const steps = Array.from({ length: stepsTotal }, (_, i) => {
        const name = stepNames?.[i] || `Step ${i + 1}`
        let status: 'completed' | 'active' | 'pending' = 'pending'
        if (i < currentStep) status = 'completed'
        else if (i === currentStep) status = 'active'
        return { name, status }
    })

    return (
        <div className="space-y-2" role="progressbar" aria-valuenow={currentStep} aria-valuemax={stepsTotal}>
            {steps.map((step, i) => (
                <div key={i} className="flex items-center gap-3 text-sm">
                    <span className="w-5 text-center">
                        {step.status === 'completed' && <span className="text-green-500">&#10003;</span>}
                        {step.status === 'active' && <span className="text-primary animate-spin inline-block">&#9696;</span>}
                        {step.status === 'pending' && <span className="text-muted-foreground/40">&#9711;</span>}
                    </span>
                    <span className={
                        step.status === 'completed' ? 'text-green-700 dark:text-green-400' :
                        step.status === 'active' ? 'text-primary font-medium' :
                        'text-muted-foreground'
                    }>
                        {step.name}
                    </span>
                </div>
            ))}
        </div>
    )
}
