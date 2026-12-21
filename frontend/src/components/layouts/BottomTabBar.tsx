'use client'

import { useRouter, usePathname } from 'next/navigation'
import { motion } from 'framer-motion'
import { FileText, MessageSquare, Sparkles, Settings } from 'lucide-react'
import { cn } from '@/lib/utils'

const TABS = [
    { href: '/documents', label: 'Sources', icon: FileText },
    { href: '/chat', label: 'Chat', icon: MessageSquare },
    { href: '/studio', label: 'Studio', icon: Sparkles },
    { href: '/settings', label: 'Settings', icon: Settings },
] as const

export function BottomTabBar() {
    const router = useRouter()
    const pathname = usePathname()

    const isActive = (href: string) =>
        pathname === href || pathname.startsWith(href + '/')

    return (
        <nav className="md:hidden fixed bottom-0 inset-x-0 z-40 bg-card border-t border-border pb-[env(safe-area-inset-bottom)]">
            <div className="flex items-center justify-around h-12 relative">
                {TABS.map((tab) => {
                    const Icon = tab.icon
                    const active = isActive(tab.href)
                    return (
                        <button
                            key={tab.href}
                            onClick={() => router.push(tab.href)}
                            className={cn(
                                'relative flex flex-col items-center justify-center gap-0.5 flex-1 h-full transition-all active:scale-95',
                                active
                                    ? 'text-primary'
                                    : 'text-muted-foreground'
                            )}
                            aria-label={tab.label}
                        >
                            {active && (
                                <motion.div
                                    layoutId="tab-indicator"
                                    className="absolute top-0 left-1/2 -translate-x-1/2 w-8 h-0.5 rounded-full bg-primary"
                                    transition={{ type: 'spring', stiffness: 500, damping: 35 }}
                                />
                            )}
                            <Icon className="w-5 h-5" />
                            <span className="text-[10px] font-medium leading-none hidden min-[400px]:block">
                                {tab.label}
                            </span>
                        </button>
                    )
                })}
            </div>
        </nav>
    )
}
