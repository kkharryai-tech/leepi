"use client"

import { Suspense } from 'react'
import { ChatPageContent } from '../../_components/ChatPageContent'

export default function ChatSessionPage() {
    return (
        <Suspense>
            <ChatPageContent />
        </Suspense>
    )
}
