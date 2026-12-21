import Link from 'next/link'
import { LeepiLogo } from '@/components/ui/leepi-logo'

const FOOTER_COLUMNS = [
    {
        title: 'Product',
        links: [
            { label: 'Features', href: '/features' },
            { label: 'Use Cases', href: '/use-cases' },
            { label: 'Tools', href: '/tools' },
        ],
    },
    {
        title: 'Platform',
        links: [
            { label: 'Chat', href: '/chat' },
            { label: 'Studio', href: '/studio' },
            { label: 'Sources', href: '/documents' },
        ],
    },
] as const

export function Footer() {
    return (
        <footer className="border-t border-white/[0.06]">
            <div className="mx-auto max-w-7xl px-4 py-10 sm:py-16 sm:px-6 lg:px-8">
                <div className="grid grid-cols-2 gap-6 sm:gap-8">
                    {FOOTER_COLUMNS.map((column) => (
                        <div key={column.title}>
                            <h3 className="text-xs font-medium uppercase tracking-wider text-white/30">
                                {column.title}
                            </h3>
                            <ul className="mt-4 space-y-2.5">
                                {column.links.map((link) => (
                                    <li key={link.label}>
                                        <Link
                                            href={link.href}
                                            className="text-sm text-white/40 transition-colors duration-200 hover:text-white/80"
                                        >
                                            {link.label}
                                        </Link>
                                    </li>
                                ))}
                            </ul>
                        </div>
                    ))}
                </div>

                <div className="mt-12 flex flex-col items-center gap-3 border-t border-white/[0.06] pt-8 text-center sm:flex-row sm:justify-between sm:text-left">
                    <LeepiLogo size="sm" />
                    <a
                        href="mailto:support@leepi.ai"
                        className="text-xs text-white/30 transition-colors duration-200 hover:text-white/60"
                    >
                        support@leepi.ai
                    </a>
                </div>
            </div>
        </footer>
    )
}
