/**
 * Empty state illustrations — hand-crafted inline SVGs using brand colors.
 *
 * All illustrations are `aria-hidden` (decorative) per Carbon Design System guidance.
 *
 * Usage:
 * ```tsx
 * <EmptyStateIllustration variant="knowledge-base" />
 * ```
 */

import React from 'react'
import { cn } from '@/lib/utils'

type Variant = 'knowledge-base' | 'workflows' | 'chat' | 'search' | 'apps'

interface Props {
    variant: Variant
    className?: string
}

export function EmptyStateIllustration({ variant, className }: Props) {
    const Illustration = ILLUSTRATIONS[variant]
    return (
        <div data-testid={`empty-illustration-${variant}`} className={cn('flex items-center justify-center', className)}>
            <Illustration />
        </div>
    )
}

/** Brand colors */
const C = {
    primary: '#ff6b35',
    lavender: '#c3a6ff',
    peach: '#ffb088',
    ink: '#1a1a2e',
    muted: '#94a3b8',
}

/** Knowledge Base — stacked documents with a search lens */
function KnowledgeBaseIllustration() {
    return (
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" aria-hidden="true">
            {/* Back doc */}
            <rect x="16" y="12" width="40" height="52" rx="4" fill={C.lavender} opacity="0.3" />
            {/* Middle doc */}
            <rect x="22" y="8" width="40" height="52" rx="4" fill={C.peach} opacity="0.5" />
            {/* Front doc */}
            <rect x="28" y="4" width="40" height="52" rx="4" fill="white" stroke={C.primary} strokeWidth="2" />
            {/* Lines on front doc */}
            <line x1="34" y1="16" x2="58" y2="16" stroke={C.muted} strokeWidth="2" strokeLinecap="round" opacity="0.4" />
            <line x1="34" y1="24" x2="54" y2="24" stroke={C.muted} strokeWidth="2" strokeLinecap="round" opacity="0.3" />
            <line x1="34" y1="32" x2="56" y2="32" stroke={C.muted} strokeWidth="2" strokeLinecap="round" opacity="0.3" />
            {/* Search lens */}
            <circle cx="58" cy="58" r="12" fill="white" stroke={C.primary} strokeWidth="2.5" />
            <line x1="66" y1="66" x2="74" y2="74" stroke={C.primary} strokeWidth="2.5" strokeLinecap="round" />
            <circle cx="58" cy="58" r="5" fill={C.primary} opacity="0.15" />
        </svg>
    )
}

/** Workflows — gear + sparkle + flow arrows */
function WorkflowsIllustration() {
    return (
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" aria-hidden="true">
            {/* Flow line */}
            <path d="M16 40 H30 L38 28 H50 L58 40 H72" stroke={C.lavender} strokeWidth="2" strokeLinecap="round" fill="none" opacity="0.5" />
            {/* Node circles */}
            <circle cx="16" cy="40" r="6" fill={C.peach} opacity="0.6" />
            <circle cx="44" cy="28" r="6" fill={C.lavender} opacity="0.6" />
            <circle cx="72" cy="40" r="6" fill={C.primary} opacity="0.4" />
            {/* Sparkle */}
            <path d="M40 52 L42 58 L48 60 L42 62 L40 68 L38 62 L32 60 L38 58 Z" fill={C.primary} opacity="0.7" />
            {/* Small sparkle */}
            <path d="M60 16 L61 19 L64 20 L61 21 L60 24 L59 21 L56 20 L59 19 Z" fill={C.lavender} opacity="0.6" />
        </svg>
    )
}

/** Chat — speech bubbles */
function ChatIllustration() {
    return (
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" aria-hidden="true">
            {/* Large bubble (left) */}
            <rect x="8" y="16" width="44" height="28" rx="14" fill={C.primary} opacity="0.15" />
            <rect x="8" y="16" width="44" height="28" rx="14" stroke={C.primary} strokeWidth="1.5" fill="none" />
            {/* Bubble tail */}
            <path d="M20 44 L16 52 L28 44" fill={C.primary} opacity="0.15" />
            <path d="M20 44 L16 52 L28 44" stroke={C.primary} strokeWidth="1.5" fill="none" />
            {/* Dots inside large bubble */}
            <circle cx="22" cy="30" r="2.5" fill={C.primary} opacity="0.5" />
            <circle cx="30" cy="30" r="2.5" fill={C.primary} opacity="0.4" />
            <circle cx="38" cy="30" r="2.5" fill={C.primary} opacity="0.3" />
            {/* Small bubble (right) */}
            <rect x="36" y="42" width="36" height="22" rx="11" fill={C.lavender} opacity="0.2" />
            <rect x="36" y="42" width="36" height="22" rx="11" stroke={C.lavender} strokeWidth="1.5" fill="none" />
            {/* Lines inside small bubble */}
            <line x1="44" y1="51" x2="62" y2="51" stroke={C.lavender} strokeWidth="2" strokeLinecap="round" opacity="0.5" />
            <line x1="44" y1="57" x2="56" y2="57" stroke={C.lavender} strokeWidth="2" strokeLinecap="round" opacity="0.3" />
        </svg>
    )
}

/** Search — magnifying glass with results */
function SearchIllustration() {
    return (
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" aria-hidden="true">
            {/* Result cards */}
            <rect x="8" y="12" width="52" height="14" rx="4" fill={C.peach} opacity="0.2" stroke={C.peach} strokeWidth="1" />
            <rect x="8" y="32" width="52" height="14" rx="4" fill={C.lavender} opacity="0.15" stroke={C.lavender} strokeWidth="1" />
            <rect x="8" y="52" width="52" height="14" rx="4" fill={C.muted} opacity="0.1" stroke={C.muted} strokeWidth="1" />
            {/* Lines on cards */}
            <line x1="14" y1="19" x2="40" y2="19" stroke={C.peach} strokeWidth="2" strokeLinecap="round" opacity="0.5" />
            <line x1="14" y1="39" x2="36" y2="39" stroke={C.lavender} strokeWidth="2" strokeLinecap="round" opacity="0.4" />
            <line x1="14" y1="59" x2="32" y2="59" stroke={C.muted} strokeWidth="2" strokeLinecap="round" opacity="0.3" />
            {/* Magnifying glass */}
            <circle cx="62" cy="56" r="10" fill="white" stroke={C.primary} strokeWidth="2.5" />
            <line x1="69" y1="63" x2="76" y2="70" stroke={C.primary} strokeWidth="2.5" strokeLinecap="round" />
        </svg>
    )
}

/** Apps — connected nodes */
function AppsIllustration() {
    return (
        <svg width="80" height="80" viewBox="0 0 80 80" fill="none" aria-hidden="true">
            {/* Center circle */}
            <circle cx="40" cy="40" r="12" fill={C.primary} opacity="0.15" stroke={C.primary} strokeWidth="2" />
            {/* Orbiting circles */}
            <circle cx="20" cy="20" r="8" fill={C.lavender} opacity="0.3" stroke={C.lavender} strokeWidth="1.5" />
            <circle cx="60" cy="20" r="8" fill={C.peach} opacity="0.3" stroke={C.peach} strokeWidth="1.5" />
            <circle cx="20" cy="60" r="8" fill={C.peach} opacity="0.3" stroke={C.peach} strokeWidth="1.5" />
            <circle cx="60" cy="60" r="8" fill={C.lavender} opacity="0.3" stroke={C.lavender} strokeWidth="1.5" />
            {/* Connecting lines */}
            <line x1="27" y1="25" x2="33" y2="33" stroke={C.muted} strokeWidth="1.5" strokeDasharray="3 3" opacity="0.4" />
            <line x1="53" y1="25" x2="47" y2="33" stroke={C.muted} strokeWidth="1.5" strokeDasharray="3 3" opacity="0.4" />
            <line x1="27" y1="55" x2="33" y2="47" stroke={C.muted} strokeWidth="1.5" strokeDasharray="3 3" opacity="0.4" />
            <line x1="53" y1="55" x2="47" y2="47" stroke={C.muted} strokeWidth="1.5" strokeDasharray="3 3" opacity="0.4" />
            {/* Inner icon (plug shape) */}
            <circle cx="40" cy="40" r="4" fill={C.primary} opacity="0.5" />
        </svg>
    )
}

const ILLUSTRATIONS: Record<Variant, () => React.ReactElement> = {
    'knowledge-base': KnowledgeBaseIllustration,
    workflows: WorkflowsIllustration,
    chat: ChatIllustration,
    search: SearchIllustration,
    apps: AppsIllustration,
}
