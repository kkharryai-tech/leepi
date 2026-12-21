import { ImageResponse } from 'next/og'

export const runtime = 'edge'

export const size = {
    width: 32,
    height: 32,
}
export const contentType = 'image/png'

export default async function Icon() {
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
                    borderRadius: 5,
                }}
            >
                <span
                    style={{
                        fontSize: 22,
                        fontFamily: 'Patrick Hand',
                        color: '#ff6b35',
                        lineHeight: 1,
                    }}
                >
                    L
                </span>
                <span
                    style={{
                        fontSize: 7,
                        fontWeight: 600,
                        color: '#fafafa',
                        lineHeight: 1,
                        marginTop: -8,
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
