import { ImageResponse } from 'next/og'

export const runtime = 'edge'

export const alt = 'Shared Result - Leepi.ai'
export const size = {
    width: 1200,
    height: 630,
}
export const contentType = 'image/png'

export default async function Image({ params }: { params: Promise<{ token: string }> }) {
    const { token } = await params

    let workflowName = 'Shared Result'
    let vertical = ''

    try {
        const res = await fetch(
            `${process.env.NEXT_PUBLIC_BACKEND_URL}/api/v1/workflows/shared/${token}`,
            { next: { revalidate: 3600 } }
        )

        if (res.ok) {
            const data = await res.json()
            if (data.workflow_name) {
                workflowName = data.workflow_name.replace(/_/g, ' ')
            }
            if (data.vertical) {
                vertical = data.vertical
            }
        }
    } catch {
        // Use fallback values
    }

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
                        width: 64,
                        height: 64,
                        borderRadius: 14,
                        background: 'linear-gradient(135deg, #ff6b35, #ffb088)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        fontSize: 32,
                        fontWeight: 700,
                        color: 'white',
                        marginBottom: 20,
                        boxShadow: '0 8px 32px rgba(255, 107, 53, 0.3)',
                    }}
                >
                    L
                </div>

                {/* Brand */}
                <div
                    style={{
                        fontSize: 20,
                        color: '#a1a1aa',
                        marginBottom: 24,
                        letterSpacing: 1,
                    }}
                >
                    Leepi.ai
                </div>

                {/* Workflow name */}
                <div
                    style={{
                        fontSize: 44,
                        fontWeight: 700,
                        color: 'white',
                        textAlign: 'center',
                        maxWidth: 900,
                        lineHeight: 1.2,
                        marginBottom: vertical ? 16 : 0,
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                    }}
                >
                    {workflowName.length > 60
                        ? workflowName.slice(0, 57) + '...'
                        : workflowName}
                </div>

                {/* Vertical label */}
                {vertical && (
                    <div
                        style={{
                            padding: '8px 24px',
                            borderRadius: 999,
                            border: '1px solid rgba(255, 107, 53, 0.3)',
                            color: '#ffb088',
                            fontSize: 18,
                            marginTop: 8,
                        }}
                    >
                        {vertical}
                    </div>
                )}
            </div>
        ),
        { ...size }
    )
}
