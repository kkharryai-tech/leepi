import { ImageResponse } from 'next/og'

export const runtime = 'edge'

export const alt = 'Leepi.ai - Turn Information into Intelligence'
export const size = {
    width: 1200,
    height: 630,
}
export const contentType = 'image/png'

export default async function Image() {
    return new ImageResponse(
        (
            <div
                style={{
                    background: 'linear-gradient(135deg, #1a1a1a 0%, #1a1a2e 50%, #242424 100%)',
                    width: '100%',
                    height: '100%',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontFamily: 'sans-serif',
                }}
            >
                {/* Logo */}
                <div
                    style={{
                        width: 80,
                        height: 80,
                        borderRadius: 16,
                        background: 'linear-gradient(135deg, #ff6b35, #ffb088)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        fontSize: 40,
                        fontWeight: 700,
                        color: 'white',
                        marginBottom: 24,
                        boxShadow: '0 8px 32px rgba(255, 107, 53, 0.3)',
                    }}
                >
                    L
                </div>

                {/* Title */}
                <div
                    style={{
                        fontSize: 48,
                        fontWeight: 700,
                        color: 'white',
                        marginBottom: 12,
                    }}
                >
                    Leepi.ai
                </div>

                {/* Subtitle */}
                <div
                    style={{
                        fontSize: 24,
                        color: '#a1a1aa',
                        textAlign: 'center',
                        maxWidth: 600,
                    }}
                >
                    Turn Information into Intelligence
                </div>

                {/* Features */}
                <div
                    style={{
                        display: 'flex',
                        gap: 32,
                        marginTop: 48,
                    }}
                >
                    {['RAG Pipeline', 'Smart Search', 'Team Collaboration'].map((feature) => (
                        <div
                            key={feature}
                            style={{
                                padding: '8px 20px',
                                borderRadius: 999,
                                border: '1px solid rgba(255, 107, 53, 0.3)',
                                color: '#ffb088',
                                fontSize: 16,
                            }}
                        >
                            {feature}
                        </div>
                    ))}
                </div>
            </div>
        ),
        { ...size }
    )
}
