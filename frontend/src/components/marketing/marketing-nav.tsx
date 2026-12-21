'use client'

import { useState } from 'react'
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { Menu, X } from 'lucide-react'
import { LeepiLogo } from '@/components/ui/leepi-logo'
import { cn } from '@/lib/utils'

const NAV_LINKS = [
    { href: '/features', label: 'Features' },
    { href: '/gallery', label: 'Gallery' },
    { href: '/tools', label: 'Tools' },
    { href: '/use-cases', label: 'Use Cases' },
] as const

export function MarketingNav() {
    const [mobileOpen, setMobileOpen] = useState(false)
    const pathname = usePathname()

    const isActive = (href: string) =>
        pathname === href || pathname.startsWith(href + '/')

    return (
        <header className="sticky top-0 z-50 w-full border-b border-white/[0.06] bg-background/80 backdrop-blur-xl supports-[backdrop-filter]:bg-background/60">
            <nav className="mx-auto flex h-14 md:h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
                {/* Logo */}
                <Link href="/" className="shrink-0">
                    <LeepiLogo size="md" />
                </Link>

                {/* Desktop links */}
                <ul className="hidden items-center gap-7 md:flex">
                    {NAV_LINKS.map(({ href, label }) => (
                        <li key={href}>
                            <Link
                                href={href}
                                className={cn(
                                    'text-[13px] font-medium transition-colors',
                                    isActive(href)
                                        ? 'text-white'
                                        : 'text-white/50 hover:text-white'
                                )}
                            >
                                {label}
                            </Link>
                        </li>
                    ))}
                </ul>

                {/* Desktop auth buttons */}
                <div className="hidden items-center gap-3 md:flex">
                    <Link
                        href="/login"
                        className="text-[13px] font-medium text-white/50 transition-colors hover:text-white"
                    >
                        Log In
                    </Link>
                    <Link
                        href="/register"
                        className="btn-gradient inline-flex h-9 items-center rounded-xl px-5 text-[13px] font-medium"
                    >
                        Start Free
                    </Link>
                </div>

                {/* Mobile hamburger */}
                <button
                    type="button"
                    className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-md p-2 text-white/50 transition-colors hover:text-white md:hidden"
                    onClick={() => setMobileOpen((prev) => !prev)}
                    aria-label={mobileOpen ? 'Close menu' : 'Open menu'}
                >
                    {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
                </button>
            </nav>

            {/* Mobile slide-out */}
            <div
                className={cn(
                    'overflow-hidden border-t border-white/[0.06] transition-[max-height] duration-300 ease-in-out md:hidden',
                    mobileOpen ? 'max-h-80' : 'max-h-0 border-t-0'
                )}
            >
                <div className="space-y-1 px-4 pb-4 pt-2">
                    {NAV_LINKS.map(({ href, label }) => (
                        <Link
                            key={href}
                            href={href}
                            className={cn(
                                'block min-h-[44px] rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                                isActive(href)
                                    ? 'bg-white/[0.06] text-white'
                                    : 'text-white/50 hover:bg-white/[0.06] hover:text-white'
                            )}
                            onClick={() => setMobileOpen(false)}
                        >
                            {label}
                        </Link>
                    ))}

                    <hr className="my-2 border-white/[0.06]" />

                    <Link
                        href="/login"
                        className="block min-h-[44px] rounded-lg px-3 py-2 text-sm font-medium text-white/50 transition-colors hover:bg-white/[0.06] hover:text-white"
                        onClick={() => setMobileOpen(false)}
                    >
                        Log In
                    </Link>
                    <Link
                        href="/register"
                        className="mt-1 block min-h-[44px] btn-gradient rounded-xl px-3 py-2 text-center text-sm font-medium"
                        onClick={() => setMobileOpen(false)}
                    >
                        Start Free
                    </Link>
                </div>
            </div>
        </header>
    )
}
