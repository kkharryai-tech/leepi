import { ImageResponse } from 'next/og'

export const runtime = 'edge'

export const size = {
    width: 180,
    height: 180,
}
export const contentType = 'image/png'

export default async function AppleIcon() {
    const fontData = await fetch(
        'https://fonts.gstatic.com/s/patrickhand/v23/LDI1apSQOAYtSuYWp8ZhfYe8XsLLubg.ttf'
    ).then((res) => res.arrayBuffer())

    return new ImageResponse(
        (
            <div
                style={{
                    width: '100%',
                    height: '100%',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: '#1a1a2e',
                    borderRadius: 28,
                }}
            >
                <span
                    style={{
                        fontSize: 120,
                        fontFamily: 'Patrick Hand',
                        color: '#ff6b35',
                        lineHeight: 1,
                    }}
                >
                    L
                </span>
                <span
                    style={{
                        fontSize: 38,
                        fontWeight: 600,
                        color: '#fafafa',
                        lineHeight: 1,
                        marginTop: -44,
                    }}
                >
                    .ai
                </span>
            </div>
        ),
        {
            ...size,
            fonts: [
                {
                    name: 'Patrick Hand',
                    data: fontData,
                    style: 'normal',
                    weight: 400,
                },
            ],
        }
    )
}
