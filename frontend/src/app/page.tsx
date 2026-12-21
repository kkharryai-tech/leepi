"use client"

/**
 * Landing Page — Dual-mode root route.
 *
 * Auth users: Redirect to /chat (full-featured chat with PageShell navigation).
 * Unauth users: Marketing hero with logo and search bar (redirects to login).
 */

import { useState, useEffect, useCallback } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'
import { motion, AnimatePresence } from 'framer-motion'
import {
    Plus,
    Clock,
    Search,
    Sparkles,
    FileText,
    Sun,
    Moon,
    User,
} from 'lucide-react'
import { useAuth } from '@/stores/auth-store'
import { useTheme } from '@/components/theme-provider'
import { CommandPalette } from '@/components/ui/command-palette'
import { cn } from '@/lib/utils'
import { LeepiLogo } from '@/components/ui/leepi-logo'

const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
        opacity: 1,
        transition: { staggerChildren: 0.1, delayChildren: 0.2 },
    },
} as const

const itemVariants = {
    hidden: { opacity: 0, y: 20 },
    visible: {
        opacity: 1,
        y: 0,
        transition: { type: "spring" as const, stiffness: 300, damping: 24 },
    },
}

const logoVariants = {
    hidden: { opacity: 0, scale: 0.8 },
    visible: {
        opacity: 1,
        scale: 1,
        transition: { type: "spring" as const, stiffness: 200, damping: 20, delay: 0.1 },
    },
}

export default function HomePage() {
    const { isAuthenticated } = useAuth()
    const router = useRouter()
    const searchParams = useSearchParams()

    // Wait for Zustand persist to rehydrate from localStorage before deciding
    // what to render. Without this, there's a flash where isAuthenticated is
    // still false (initial state) and LandingHero renders briefly.
    const [storeReady, setStoreReady] = useState(
        useAuth.persist?.hasHydrated() ?? false
    )
    useEffect(() => {
        if (useAuth.persist?.hasHydrated()) {
            setStoreReady(true)
            return
        }
        return useAuth.persist.onFinishHydration(() => setStoreReady(true))
    }, [])

    // Redirect authenticated users to /chat (preserving query params)
    useEffect(() => {
        if (!storeReady || !isAuthenticated) return

        const session = searchParams.get('session')
        const q = searchParams.get('q')

        if (session) {
            router.replace(`/chat/sessions/${session}`)
        } else if (q) {
            router.replace(`/chat?q=${q}`)
        } else {
            router.replace('/chat')
        }
    }, [storeReady, isAuthenticated, router, searchParams])

    // Show blank screen until we know the real auth state
    if (!storeReady) return <div className="min-h-screen bg-background" />

    // Auth users see blank while redirect is in progress
    if (isAuthenticated) return <div className="min-h-screen bg-background" />

    return <LandingHero />
}

/* ─────────────────────────── Unauthenticated: Landing Hero ─────────────────────────── */

const ROTATING_PLACEHOLDERS = [
    'Turn your files into answers, apps, and insights...',
    '"What does the Q3 report say about churn?"',
    '"What are the latest trends in AI regulation?"',
    '"Build a project tracker from my meeting notes"',
]

function useRotatingPlaceholder(interval = 4000) {
    const [index, setIndex] = useState(0)

    useEffect(() => {
        const timer = setInterval(() => {
            setIndex((prev) => (prev + 1) % ROTATING_PLACEHOLDERS.length)
        }, interval)
        return () => clearInterval(timer)
    }, [interval])

    return ROTATING_PLACEHOLDERS[index]
}

function LandingHero() {
    const router = useRouter()
    const { theme, setTheme } = useTheme()
    const [query, setQuery] = useState('')
    const [isFocused, setIsFocused] = useState(false)
    const placeholder = useRotatingPlaceholder()

    const handleSearch = () => {
        if (query.trim()) {
            router.push('/login?redirect=' + encodeURIComponent('/chat?q=' + encodeURIComponent(query)))
        } else {
            router.push('/login')
        }
    }

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && query.trim()) {
            handleSearch()
        }
    }

    return (
        <div className="min-h-dvh bg-background flex flex-col md:flex-row">
            {/* Icon Sidebar — desktop only */}
            <aside className="hidden md:flex w-16 bg-card border-r border-foreground/20 flex-col items-center py-4">
                <motion.button
                    onClick={() => router.push('/')}
                    className="mb-6"
                    initial={{ opacity: 0, scale: 0.5 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ type: "spring", stiffness: 300, damping: 20 }}
                >
                    <LeepiLogo size="sm" variant="nav" />
                </motion.button>

                <motion.button
                    onClick={() => router.push('/login')}
                    className="w-10 h-10 rounded-xl bg-secondary hover:bg-accent flex items-center justify-center text-muted-foreground hover:text-foreground transition-all duration-200 mb-6 hover:scale-105 active:scale-95"
                    aria-label="New Chat"
                    whileHover={{ y: -2 }}
                    whileTap={{ scale: 0.95 }}
                >
                    <Plus className="w-5 h-5" />
                </motion.button>

                <nav className="flex flex-col gap-2 mb-auto">
                    <NavButton icon={Clock} label="History" onClick={() => router.push('/login')} />
                    <NavButton icon={FileText} label="Sources" onClick={() => router.push('/login')} />
                    <NavButton icon={Sparkles} label="Studio" onClick={() => router.push('/login')} />
                </nav>

                <div className="flex flex-col gap-2">
                    <motion.button
                        onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
                        className="w-10 h-10 rounded-xl hover:bg-secondary flex items-center justify-center text-muted-foreground hover:text-foreground transition-all duration-200"
                        aria-label="Toggle theme"
                        whileHover={{ y: -2 }}
                        whileTap={{ scale: 0.95 }}
                    >
                        <AnimatePresence mode="wait">
                            <motion.div
                                key={theme}
                                initial={{ rotate: -90, opacity: 0 }}
                                animate={{ rotate: 0, opacity: 1 }}
                                exit={{ rotate: 90, opacity: 0 }}
                                transition={{ duration: 0.2 }}
                            >
                                {theme === 'dark' ? <Sun className="w-5 h-5" /> : <Moon className="w-5 h-5" />}
                            </motion.div>
                        </AnimatePresence>
                    </motion.button>

                    <motion.button
                        onClick={() => router.push('/login')}
                        className="w-10 h-10 rounded-full border border-border hover:border-primary flex items-center justify-center text-muted-foreground hover:text-foreground transition-all duration-200"
                        aria-label="Sign In"
                        whileHover={{ scale: 1.05 }}
                        whileTap={{ scale: 0.95 }}
                    >
                        <User className="w-4 h-4" />
                    </motion.button>
                </div>
            </aside>

            {/* Mobile Header — visible below md */}
            <div className="md:hidden flex items-center justify-between h-12 px-4 border-b border-border bg-card shrink-0">
                <LeepiLogo size="sm" variant="nav" />
                <button
                    onClick={() => router.push('/login')}
                    className="px-4 py-1.5 rounded-lg text-sm font-medium bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
                >
                    Sign In
                </button>
            </div>

            {/* Main Content */}
            <div className="flex-1 flex flex-col overflow-y-auto">
                <motion.div
                    className="flex-1 flex flex-col items-center justify-center px-4"
                    variants={containerVariants}
                    initial="hidden"
                    animate="visible"
                >
                    <motion.div className="mb-8 sm:mb-12 text-center" variants={logoVariants}>
                        <LeepiLogo size="lg" variant="hero" className="text-5xl sm:text-7xl" />
                    </motion.div>

                    <motion.div className="w-full max-w-2xl mb-8" variants={itemVariants}>
                        <div
                            className={cn(
                                "relative group rounded-2xl transition-all duration-300",
                                isFocused && "shadow-lg shadow-primary/10"
                            )}
                        >
                            <div
                                className={cn(
                                    "absolute -inset-0.5 rounded-2xl bg-gradient-to-r from-primary/50 to-primary/30 opacity-0 blur transition-all duration-300",
                                    isFocused && "opacity-100"
                                )}
                            />
                            <div className="relative">
                                <Search className="absolute left-5 top-1/2 -translate-y-1/2 w-5 h-5 text-muted-foreground" />
                                <input
                                    type="text"
                                    value={query}
                                    onChange={(e) => setQuery(e.target.value)}
                                    onKeyDown={handleKeyDown}
                                    onFocus={() => setIsFocused(true)}
                                    onBlur={() => setIsFocused(false)}
                                    placeholder={query ? '' : placeholder}
                                    className="w-full pl-12 pr-16 sm:pl-14 sm:pr-32 py-4 sm:py-5 text-sm sm:text-base bg-card text-foreground placeholder-muted-foreground border border-border focus:border-primary/50 focus:outline-none rounded-2xl transition-all duration-200"
                                    autoFocus
                                />
                                <div className="absolute right-3 top-1/2 -translate-y-1/2 flex items-center gap-2">
                                    <AnimatePresence>
                                        {query && (
                                            <motion.button
                                                onClick={handleSearch}
                                                className="p-2.5 bg-primary hover:bg-primary/90 text-primary-foreground rounded-xl transition-colors"
                                                aria-label="Search"
                                                initial={{ opacity: 0, scale: 0.8 }}
                                                animate={{ opacity: 1, scale: 1 }}
                                                exit={{ opacity: 0, scale: 0.8 }}
                                                whileHover={{ scale: 1.05 }}
                                                whileTap={{ scale: 0.95 }}
                                            >
                                                <Sparkles className="w-5 h-5" />
                                            </motion.button>
                                        )}
                                    </AnimatePresence>
                                </div>
                            </div>
                        </div>
                    </motion.div>

                </motion.div>
            </div>

            <CommandPalette />
        </div>
    )
}

/* ─────────────────────────── Shared: NavButton ─────────────────────────── */

function NavButton({
    icon: Icon,
    label,
    onClick,
    active,
}: {
    icon: React.ComponentType<{ className?: string }>
    label: string
    onClick: () => void
    active?: boolean
}) {
    return (
        <motion.button
            onClick={onClick}
            className={cn(
                "w-10 h-10 rounded-xl flex items-center justify-center transition-all duration-200",
                active
                    ? "bg-primary/10 text-primary"
                    : "hover:bg-secondary text-muted-foreground hover:text-foreground"
            )}
            aria-label={label}
            title={label}
            whileHover={{ y: -2 }}
            whileTap={{ scale: 0.95 }}
        >
            <Icon className="w-5 h-5" />
        </motion.button>
    )
}
