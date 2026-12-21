/**
 * ConfettiBurst — CSS-only confetti animation. Zero dependencies.
 *
 * Brand colors: orange (#ff6b35), lavender (#c3a6ff), peach (#ffb088),
 * amber (#f59e0b), blue (#3b82f6).
 *
 * 25 particles scattered via CSS keyframes. Auto-cleans after 2s.
 */

'use client'

import { useState, useEffect, useCallback, useMemo } from 'react'

const COLORS = ['#ff6b35', '#c3a6ff', '#ffb088', '#f59e0b', '#3b82f6']
const PARTICLE_COUNT = 25
const DURATION_MS = 2000

interface ConfettiBurstProps {
    active: boolean
    onDone?: () => void
}

/** Deterministic particle config seeded from index. */
function makeParticle(i: number) {
    const angle = (i / PARTICLE_COUNT) * 360
    const distance = 60 + (i * 7) % 80
    const rotation = (i * 137) % 360
    const delay = (i * 31) % 300
    const size = 4 + (i % 4) * 2
    const color = COLORS[i % COLORS.length]

    return {
        color,
        size,
        style: {
            '--angle': `${angle}deg`,
            '--distance': `${distance}px`,
            '--rotation': `${rotation}deg`,
            '--delay': `${delay}ms`,
            width: `${size}px`,
            height: `${size}px`,
            backgroundColor: color,
            borderRadius: i % 3 === 0 ? '50%' : i % 3 === 1 ? '2px' : '0',
            animationDelay: `${delay}ms`,
        } as React.CSSProperties,
    }
}

export function ConfettiBurst({ active, onDone }: ConfettiBurstProps) {
    useEffect(() => {
        if (!active) return
        const timer = setTimeout(() => onDone?.(), DURATION_MS + 300)
        return () => clearTimeout(timer)
    }, [active, onDone])

    const particles = useMemo(
        () => Array.from({ length: PARTICLE_COUNT }, (_, i) => makeParticle(i)),
        [],
    )

    if (!active) return null

    return (
        <>
            <style>{`
                @keyframes confetti-scatter {
                    0% {
                        transform: translate(0, 0) rotate(0deg) scale(1);
                        opacity: 1;
                    }
                    70% {
                        opacity: 1;
                    }
                    100% {
                        transform:
                            translate(
                                calc(cos(var(--angle)) * var(--distance)),
                                calc(sin(var(--angle)) * var(--distance) - 40px)
                            )
                            rotate(var(--rotation))
                            scale(0);
                        opacity: 0;
                    }
                }
                .confetti-particle {
                    position: absolute;
                    top: 50%;
                    left: 50%;
                    animation: confetti-scatter ${DURATION_MS}ms cubic-bezier(0.25, 0.46, 0.45, 0.94) forwards;
                    animation-delay: var(--delay);
                    pointer-events: none;
                }
            `}</style>
            <div
                data-testid="confetti-burst"
                className="absolute inset-0 overflow-hidden pointer-events-none z-50"
            >
                {particles.map((p, i) => (
                    <div key={i} className="confetti-particle" style={p.style} />
                ))}
            </div>
        </>
    )
}

/** Hook: call `fire()` to trigger a confetti burst. Render `<ConfettiComponent />`. */
export function useConfetti() {
    const [active, setActive] = useState(false)

    const fire = useCallback(() => setActive(true), [])
    const handleDone = useCallback(() => setActive(false), [])

    const ConfettiComponent = useCallback(
        () => <ConfettiBurst active={active} onDone={handleDone} />,
        [active, handleDone],
    )

    return { fire, ConfettiComponent }
}
