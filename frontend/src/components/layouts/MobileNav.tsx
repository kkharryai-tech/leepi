'use client'

import { useState, useEffect } from 'react'
import { useRouter, usePathname } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import {
    FileText,
    MessageSquare,
    Sparkles,
    Settings,
    LogOut,
    X,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useAuth } from '@/stores/auth-store'
import { LeepiLogo } from '@/components/ui/leepi-logo'

const NAV_ITEMS = [
    { href: '/documents', label: 'Sources', icon: FileText },
    { href: '/chat', label: 'Chat', icon: MessageSquare },
    { href: '/studio', label: 'Studio', icon: Sparkles },
    { href: '/settings', label: 'Settings', icon: Settings },
]

interface MobileNavProps {
    isOpen: boolean
    onClose: () => void
}

export function MobileNav({ isOpen, onClose }: MobileNavProps) {
    const router = useRouter()
    const pathname = usePathname()
    const { user, logout } = useAuth()

    // "New" badge on Studio
    const [showStudioBadge, setShowStudioBadge] = useState(false)
    useEffect(() => {
        const visited = localStorage.getItem('leepi:studio-visited')
        if (!visited) setShowStudioBadge(true)
    }, [])
    useEffect(() => {
        if (pathname.startsWith('/studio')) {
            localStorage.setItem('leepi:studio-visited', '1')
            setShowStudioBadge(false)
        }
    }, [pathname])

    const handleNavigate = (href: string) => {
        router.push(href)
        onClose()
    }

    const handleLogout = () => {
        logout()
        router.push('/login')
        onClose()
    }

    const isActive = (href: string) =>
        pathname === href || pathname.startsWith(href + '/')

    return (
        <AnimatePresence>
            {isOpen && (
                <>
                    {/* Backdrop */}
                    <motion.div
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.2 }}
                        className="fixed inset-0 bg-black/50 z-50 md:hidden"
                        onClick={onClose}
                    />

                    {/* Drawer */}
                    <motion.aside
                        initial={{ x: '-100%' }}
                        animate={{ x: 0 }}
                        exit={{ x: '-100%' }}
                        transition={{
                            type: 'spring',
                            stiffness: 300,
                            damping: 30,
                        }}
                        className="fixed inset-y-0 left-0 w-[85vw] max-w-72 bg-card border-r border-border z-50 md:hidden flex flex-col"
                    >
                        {/* Header */}
                        <div className="h-12 flex items-center justify-between px-4 border-b border-border">
                            <button
                                onClick={() => handleNavigate('/chat')}
                                className="flex items-center"
                            >
                                <LeepiLogo size="md" />
                            </button>
                            <button
                                onClick={onClose}
                                className="p-2 rounded-lg hover:bg-muted hover:scale-110 active:scale-90 transition-all min-h-[44px] min-w-[44px] flex items-center justify-center"
                            >
                                <X className="w-5 h-5 text-muted-foreground" />
                            </button>
                        </div>

                        {/* Navigation */}
                        <nav className="flex-1 py-3 px-2.5 space-y-1 overflow-y-auto">
                            {NAV_ITEMS.map((item) => {
                                const Icon = item.icon
                                return (
                                    <button
                                        key={item.href}
                                        onClick={() =>
                                            handleNavigate(item.href)
                                        }
                                        className={cn(
                                            'w-full flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium transition-all active:scale-[0.98] min-h-[44px]',
                                            isActive(item.href)
                                                ? 'text-primary bg-primary/10'
                                                : 'text-muted-foreground hover:text-foreground hover:bg-muted'
                                        )}
                                    >
                                        <Icon className="w-5 h-5 flex-shrink-0" />
                                        {item.label}
                                        {item.href === '/studio' && showStudioBadge && (
                                            <span className="ml-1.5 px-1.5 py-0.5 text-[10px] font-semibold rounded-full bg-primary text-primary-foreground leading-none">
                                                New
                                            </span>
                                        )}
                                    </button>
                                )
                            })}
                        </nav>

                        {/* User section */}
                        <div className="border-t border-border p-4 space-y-3">
                            <div className="flex items-center gap-3">
                                <div className="w-9 h-9 rounded-full bg-primary/10 flex items-center justify-center text-sm font-medium text-primary flex-shrink-0">
                                    {user?.name
                                        ?.charAt(0)
                                        ?.toUpperCase() || 'U'}
                                </div>
                                <div className="min-w-0">
                                    <p className="text-sm font-medium text-foreground truncate">
                                        {user?.name || 'User'}
                                    </p>
                                    <p className="text-xs text-muted-foreground truncate">
                                        {user?.email || ''}
                                    </p>
                                </div>
                            </div>
                            <button
                                onClick={handleLogout}
                                className="w-full flex items-center gap-3 px-3 py-3 rounded-lg text-sm font-medium text-destructive hover:bg-destructive/10 transition-all active:scale-[0.98] min-h-[44px]"
                            >
                                <LogOut className="w-5 h-5 flex-shrink-0" />
                                Logout
                            </button>
                        </div>
                    </motion.aside>
                </>
            )}
        </AnimatePresence>
    )
}
