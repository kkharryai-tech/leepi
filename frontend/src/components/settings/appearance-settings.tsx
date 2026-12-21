"use client"

import { Moon, Sun, Monitor } from "lucide-react"
import { useTheme } from "@/components/theme-provider"
import { cn } from "@/lib/utils"

const themeOptions = [
    { value: "dark" as const, label: "Dark", icon: Moon },
    { value: "light" as const, label: "Light", icon: Sun },
    { value: "system" as const, label: "System", icon: Monitor },
]

export function AppearanceSettings() {
    const { theme, setTheme } = useTheme()

    return (
        <div className="space-y-6">
            <div>
                <h2 className="text-2xl font-bold text-foreground">Appearance</h2>
                <p className="text-muted-foreground mt-1">Customize how Leepi looks for you</p>
            </div>

            <div className="space-y-4">
                <h3 className="text-lg font-semibold text-foreground">Theme</h3>
                <div className="grid grid-cols-3 gap-3">
                    {themeOptions.map((option) => (
                        <button
                            key={option.value}
                            onClick={() => setTheme(option.value)}
                            className={cn(
                                "flex flex-col items-center gap-2 p-4 rounded-xl border transition-all min-h-[44px] shadow-sm hover-lift",
                                theme === option.value
                                    ? "border-primary bg-primary/10 text-foreground shadow-md"
                                    : "border-border bg-card text-muted-foreground hover:bg-muted hover:text-foreground"
                            )}
                        >
                            <option.icon className="w-6 h-6" />
                            <span className="text-sm font-medium">{option.label}</span>
                        </button>
                    ))}
                </div>
            </div>
        </div>
    )
}
