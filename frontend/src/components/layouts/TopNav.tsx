'use client'

import { useState, useEffect } from 'react'
import { useRouter, usePathname } from 'next/navigation'
import { Menu, LogOut } from 'lucide-react'
import { cn } from '@/lib/utils'
import { useAuth } from '@/stores/auth-store'
import { ThemeToggle } from '@/components/ui/ThemeToggle'
import { CommandPaletteTrigger } from '@/components/ui/command-palette'
import { LeepiLogo } from '@/components/ui/leepi-logo'
import {
    DropdownMenu,
    DropdownMenuTrigger,
    DropdownMenuContent,
    DropdownMenuItem,
} from '@/components/ui/dropdown-menu'

const NAV_LINKS = [
    { href: '/documents', label: 'Sources' },
    { href: '/chat', label: 'Chat' },
    { href: '/studio', label: 'Studio' },
]

interface TopNavProps {
    onMenuToggle?: () => void
    className?: string
}

export function TopNav({ onMenuToggle, className }: TopNavProps) {
    const router = useRouter()
    const pathname = usePathname()
    const { user, logout } = useAuth()

    // "New" badge on Studio — disappears after first visit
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

    const handleLogout = () => {
        logout()
        router.push('/login')
    }

    const isActive = (href: string) =>
        pathname === href || pathname.startsWith(href + '/')

    return (
        <header
            className={cn(
                'h-12 md:h-16 pt-[env(safe-area-inset-top)] border-b border-border flex items-center justify-between px-3 md:px-4 bg-card/80 backdrop-blur-sm sticky top-0 z-50',
                className
            )}
        >
            {/* Left: Hamburger (mobile) + Logo */}
            <div className="flex items-center gap-2 md:gap-3">
                <button
                    onClick={onMenuToggle}
                    className="md:hidden p-2 rounded-lg hover:bg-muted hover:scale-105 active:scale-95 transition-transform min-h-[44px] min-w-[44px] flex items-center justify-center"
                    aria-label="Toggle menu"
                >
                    <Menu className="w-5 h-5 text-foreground" />
                </button>

                <button
                    onClick={() => router.push('/chat')}
                    className="flex items-center hover:scale-[1.02] active:scale-[0.98] transition-transform"
                >
                    <LeepiLogo size="md" />
                </button>
            </div>

            {/* Center: Nav Links (desktop only) */}
            <nav className="hidden md:flex items-center gap-1">
                {NAV_LINKS.map((link) => (
                    <button
                        key={link.href}
                        onClick={() => router.push(link.href)}
                        className={cn(
                            'px-3 py-1.5 rounded-lg text-sm font-medium transition-all hover:scale-[1.02] active:scale-[0.98] min-h-[36px]',
                            isActive(link.href)
                                ? 'text-primary bg-primary/10'
                                : 'text-muted-foreground hover:text-foreground hover:bg-muted'
                        )}
                    >
                        {link.label}
                        {link.href === '/studio' && showStudioBadge && (
                            <span className="ml-1.5 px-1.5 py-0.5 text-[10px] font-semibold rounded-full bg-primary text-primary-foreground leading-none">
                                New
                            </span>
                        )}
                    </button>
                ))}
            </nav>

            {/* Right: Search + Theme + Avatar */}
            <div className="flex items-center gap-1.5 md:gap-2">
                <CommandPaletteTrigger className="hidden sm:flex" />
                <ThemeToggle />

                <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                        <button
                            className="w-8 h-8 rounded-full bg-primary/10 flex items-center justify-center text-sm font-medium text-primary hover:scale-105 active:scale-95 transition-transform min-h-[44px] min-w-[44px]"
                            data-testid="user-menu-trigger"
                        >
                            {user?.name?.charAt(0)?.toUpperCase() || 'U'}
                        </button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end" className="w-48">
                        <div className="px-3 py-2 border-b border-border">
                            <p className="text-sm font-medium text-foreground truncate">
                                {user?.name || 'User'}
                            </p>
                            <p className="text-xs text-muted-foreground truncate">
                                {user?.email || ''}
                            </p>
                        </div>
                        <DropdownMenuItem onClick={() => router.push('/settings')} data-testid="menu-item-settings">
                            Settings
                        </DropdownMenuItem>
                        <DropdownMenuItem
                            onClick={handleLogout}
                            className="text-destructive focus:text-destructive"
                            data-testid="menu-item-logout"
                        >
                            <LogOut className="w-4 h-4 mr-2" />
                            Logout
                        </DropdownMenuItem>
                    </DropdownMenuContent>
                </DropdownMenu>
            </div>
        </header>
    )
}
