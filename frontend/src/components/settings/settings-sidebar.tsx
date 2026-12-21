"use client"

import {
    User,
    Palette,
    Activity,
    Building2,
    Building,
    Users,
    BarChart3,
    UserCog,
    ScrollText,
    FlaskConical,
} from "lucide-react"
import { cn } from "@/lib/utils"

interface SidebarItem {
    id: string
    label: string
    icon: React.ComponentType<{ className?: string }>
}

interface SidebarSection {
    label: string
    items: SidebarItem[]
}

interface SettingsSidebarProps {
    activeTab: string
    onTabChange: (tab: string) => void
    isOrgAdmin: boolean
    isSuperuser: boolean
}

export function SettingsSidebar({ activeTab, onTabChange, isOrgAdmin, isSuperuser }: SettingsSidebarProps) {
    const sections: SidebarSection[] = [
        {
            label: "Account",
            items: [
                { id: "profile", label: "Profile", icon: User },
                { id: "appearance", label: "Appearance", icon: Palette },
                { id: "usage", label: "Usage", icon: Activity },
            ],
        },
    ]

    if (isOrgAdmin) {
        sections.push({
            label: "Workspace",
            items: [
                { id: "general", label: "General", icon: Building2 },
                { id: "members", label: "Members", icon: Users },
            ],
        })
    }

    if (isSuperuser) {
        sections.push({
            label: "System",
            items: [
                { id: "overview", label: "Overview", icon: BarChart3 },
                { id: "users", label: "Users", icon: UserCog },
                { id: "organizations", label: "Organizations", icon: Building },
                { id: "logs", label: "Logs", icon: ScrollText },
                { id: "evaluation", label: "Evaluation", icon: FlaskConical },
            ],
        })
    }

    return (
        <nav className="space-y-6">
            {sections.map((section) => (
                <div key={section.label}>
                    <h3 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-2 px-3">
                        {section.label}
                    </h3>
                    <div className="space-y-0.5">
                        {section.items.map((item) => (
                            <button
                                key={item.id}
                                onClick={() => onTabChange(item.id)}
                                className={cn(
                                    "w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm transition-colors",
                                    activeTab === item.id
                                        ? "bg-primary/10 text-primary font-medium"
                                        : "text-muted-foreground hover:text-foreground hover:bg-muted"
                                )}
                            >
                                <item.icon className="w-4 h-4" />
                                {item.label}
                            </button>
                        ))}
                    </div>
                </div>
            ))}
        </nav>
    )
}
