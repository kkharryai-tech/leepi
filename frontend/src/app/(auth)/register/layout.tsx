import type { Metadata } from 'next'

export const metadata: Metadata = {
    title: 'Sign Up Free',
    description: 'Create a free Leepi.ai account — no credit card required. Upload documents, images, audio, and video to start analyzing with AI.',
    alternates: { canonical: '/register' },
}

export default function RegisterLayout({ children }: { children: React.ReactNode }) {
    return children
}
