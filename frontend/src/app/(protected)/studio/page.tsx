import type { Metadata } from 'next'
import { WorkflowBuilder } from '@/components/workflows/builder/workflow-builder'

export const metadata: Metadata = {
    title: 'Studio',
    robots: { index: false, follow: false },
}

export default function WorkflowsPage() {
    return (
        <div className="h-full">
            <WorkflowBuilder />
        </div>
    )
}
