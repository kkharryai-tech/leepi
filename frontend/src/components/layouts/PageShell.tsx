'use client'

import { useState, type ReactNode } from 'react'
import { PanelLeft } from 'lucide-react'
import { cn } from '@/lib/utils'
import { TopNav } from './TopNav'
import { MobileNav } from './MobileNav'
import { BottomTabBar } from './BottomTabBar'
import { PageTransition } from './PageTransition'

interface PageShellProps {
    children: ReactNode
    sidebar?: ReactNode
    className?: string
}

export function PageShell({ children, sidebar, className }: PageShellProps) {
    const [mobileNavOpen, setMobileNavOpen] = useState(false)
    const [sidebarOpen, setSidebarOpen] = useState(true)

    return (
        <div className="h-dvh flex flex-col bg-background overflow-hidden">
            <TopNav onMenuToggle={() => setMobileNavOpen(true)} />
            <MobileNav
                isOpen={mobileNavOpen}
                onClose={() => setMobileNavOpen(false)}
            />
            <BottomTabBar />

            <div className="flex flex-1 overflow-hidden">
                {/* Desktop sidebar */}
                {sidebar && (
                    <aside
                        className={cn(
                            "hidden lg:flex flex-col border-r border-border bg-card/50 overflow-hidden flex-shrink-0 transition-[width,opacity] duration-150 ease-out will-change-[width]",
                            sidebarOpen ? "w-[260px] opacity-100" : "w-0 opacity-0"
                        )}
                    >
                        <div className="w-[260px] h-full overflow-y-auto">
                            {sidebar}
                        </div>
                    </aside>
                )}

                {/* Main content — flex-col + overflow-hidden so child pages control their own scroll.
                   Chat needs overflow-hidden here (its ScrollArea handles message scroll).
                   Documents/Studio/Settings have their own overflow-y-auto internally.
                   pb-[calc(3rem+env(safe-area-inset-bottom))] accounts for BottomTabBar height + safe area on mobile. */}
                <main
                    className={cn(
                        'flex-1 flex flex-col overflow-hidden pb-[calc(3rem+env(safe-area-inset-bottom,0px))] md:pb-0',
                        className
                    )}
                >
                    {/* Sidebar toggle for desktop when sidebar is available */}
                    {sidebar && (
                        <button
                            onClick={() => setSidebarOpen(!sidebarOpen)}
                            className="hidden lg:flex fixed bottom-4 left-4 z-40 w-10 h-10 rounded-full bg-card border border-border items-center justify-center shadow-md hover:shadow-lg hover:scale-105 active:scale-95 transition-all"
                            aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
                        >
                            <PanelLeft
                                className={cn(
                                    'w-4 h-4 text-muted-foreground transition-transform',
                                    !sidebarOpen && 'rotate-180'
                                )}
                            />
                        </button>
                    )}
                    <PageTransition>{children}</PageTransition>
                </main>
            </div>
        </div>
    )
}
