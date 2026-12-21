/**
 * Tool Card Component
 *
 * Small card for Tools (Finance, Analytics, Documents, etc.)
 */

import { useRouter } from 'next/navigation'
import { LucideIcon } from 'lucide-react'

interface ToolCardProps {
    id: string
    icon: LucideIcon
    title: string
    route: string
    color: string
}

export function ToolCard({ id, icon: Icon, title, route, color }: ToolCardProps) {
    const router = useRouter()

    return (
        <div
            className="flex items-center gap-3 px-4 py-3 border border-gray-200 hover:shadow-md transition-shadow cursor-pointer"
            onClick={() => router.push(route)}
        >
            <div style={{ color }}>
                <Icon className="w-6 h-6" />
            </div>
            <span className="text-sm font-medium text-black">{title}</span>
        </div>
    )
}
