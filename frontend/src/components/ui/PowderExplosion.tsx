import { motion } from 'framer-motion'

interface PowderExplosionProps {
    size?: 'sm' | 'md' | 'lg'
}

export function PowderExplosion({ size = 'md' }: PowderExplosionProps) {
    const sizeMap = {
        sm: 40,
        md: 60,
        lg: 80
    }

    const diameter = sizeMap[size]
    const colors = [
        '#ff6b35', // Leepi Orange
        '#ffb088', // Peach
        '#c3a6ff', // Lavender
        '#ff8b5c', // Light Orange
        '#f59e0b', // Amber
        '#3b82f6', // Blue
    ]

    const particles = Array.from({ length: 12 }, (_, i) => ({
        id: i,
        color: colors[i % colors.length],
        angle: (i * 360) / 12,
    }))

    return (
        <div
            className="relative flex items-center justify-center"
            style={{ width: diameter, height: diameter }}
        >
            {particles.map((particle) => (
                <motion.div
                    key={particle.id}
                    className="absolute rounded-full"
                    style={{
                        width: diameter / 6,
                        height: diameter / 6,
                        backgroundColor: particle.color,
                        opacity: 0.8,
                    }}
                    animate={{
                        x: [
                            0,
                            Math.cos((particle.angle * Math.PI) / 180) * diameter * 0.4,
                            Math.cos((particle.angle * Math.PI) / 180) * diameter * 0.8,
                            0,
                        ],
                        y: [
                            0,
                            Math.sin((particle.angle * Math.PI) / 180) * diameter * 0.4,
                            Math.sin((particle.angle * Math.PI) / 180) * diameter * 0.8,
                            0,
                        ],
                        scale: [0, 1, 0.8, 0],
                        opacity: [0, 0.8, 0.6, 0],
                    }}
                    transition={{
                        duration: 1.5,
                        repeat: Infinity,
                        ease: 'easeOut',
                        delay: particle.id * 0.05,
                    }}
                />
            ))}

            {/* Center burst */}
            <motion.div
                className="absolute rounded-full bg-white"
                style={{
                    width: diameter / 4,
                    height: diameter / 4,
                }}
                animate={{
                    scale: [0, 1.2, 0],
                    opacity: [0, 1, 0],
                }}
                transition={{
                    duration: 1.5,
                    repeat: Infinity,
                    ease: 'easeOut',
                }}
            />
        </div>
    )
}
