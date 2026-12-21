import type { Metadata } from 'next'
import { Suspense } from 'react'
import { ChatPageContent } from './_components/ChatPageContent'

export const metadata: Metadata = {
    title: 'Chat',
    robots: { index: false, follow: false },
}

export default function ChatPage() {
    return (
        <Suspense>
            <ChatPageContent />
        </Suspense>
    )
}
