'use client'

import { motion } from 'framer-motion'
import { LeepiLogo } from '@/components/ui/leepi-logo'

export default function AuthLayout({
    children,
}: {
    children: React.ReactNode
}) {
    return (
        <div className="relative min-h-screen bg-background flex items-center justify-center p-4 overflow-hidden">
            {/* Branded background accents */}
            <div className="pointer-events-none absolute inset-0">
                <div className="absolute -top-32 -left-32 h-96 w-96 rounded-full bg-primary/5 blur-3xl" />
                <div className="absolute -bottom-32 -right-32 h-96 w-96 rounded-full bg-[#c3a6ff]/5 blur-3xl" />
            </div>

            <motion.div
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.4, ease: 'easeOut' }}
                className="relative z-10 w-full max-w-md space-y-6"
            >
                <div className="text-center">
                    <LeepiLogo size="lg" variant="hero" className="inline-block" />
                </div>
                {children}
            </motion.div>
        </div>
    )
}
