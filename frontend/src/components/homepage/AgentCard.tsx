/**
 * Agent Card Component
 *
 * Large card for AI Assistants (Chat, Research)
 */

import { useRouter } from 'next/navigation'
import { LucideIcon } from 'lucide-react'

interface AgentCardProps {
    id: string
    icon: LucideIcon
    title: string
    description: string
    features: string[]
    route: string
    color: string
}

export function AgentCard({
    id,
    icon: Icon,
    title,
    description,
    features,
    route,
    color,
}: AgentCardProps) {
    const router = useRouter()

    return (
        <div
            className="border border-border p-6 hover:shadow-lg transition-shadow cursor-pointer group"
            onClick={() => router.push(route)}
        >
            {/* Icon */}
            <div className="mb-4" style={{ color }}>
                <Icon className="w-12 h-12" />
            </div>

            {/* Title & Description */}
            <h3 className="text-lg font-semibold text-foreground mb-2">{title}</h3>
            <p className="text-sm text-muted-foreground mb-4">{description}</p>

            {/* Divider */}
            <div className="border-t border-border my-4" />

            {/* Features */}
            <ul className="space-y-2 mb-6">
                {features.map((feature, i) => (
                    <li key={i} className="text-xs text-muted-foreground flex items-center gap-2">
                        <span className="w-1 h-1 bg-muted-foreground rounded-full flex-shrink-0" />
                        {feature}
                    </li>
                ))}
            </ul>

            {/* CTA Button */}
            <button
                className="w-full py-3 text-foreground font-medium hover:opacity-90 transition-opacity rounded-none"
                style={{ backgroundColor: color }}
            >
                Start {title} →
            </button>
        </div>
    )
}
