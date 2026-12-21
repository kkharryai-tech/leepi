'use client'

import { useState } from 'react'
import { Check, Copy, Link2, Mail, MessageCircle, Send } from 'lucide-react'
import { toast } from 'sonner'

interface ShareButtonsProps {
    url: string
    title: string
    description?: string
}

const SHARE_CHANNELS = [
    {
        name: 'WhatsApp',
        icon: MessageCircle,
        color: 'hover:bg-green-500/10 hover:text-green-600 dark:hover:text-green-400',
        getUrl: (url: string, title: string) =>
            `https://wa.me/?text=${encodeURIComponent(`${title}\n${url}`)}`,
    },
    {
        name: 'Twitter',
        icon: Send,
        color: 'hover:bg-sky-500/10 hover:text-sky-600 dark:hover:text-sky-400',
        getUrl: (url: string, title: string) =>
            `https://twitter.com/intent/tweet?url=${encodeURIComponent(url)}&text=${encodeURIComponent(title)}`,
    },
    {
        name: 'LinkedIn',
        icon: Link2,
        color: 'hover:bg-blue-500/10 hover:text-blue-600 dark:hover:text-blue-400',
        getUrl: (url: string) =>
            `https://linkedin.com/sharing/share-offsite?url=${encodeURIComponent(url)}`,
    },
    {
        name: 'Telegram',
        icon: Send,
        color: 'hover:bg-cyan-500/10 hover:text-cyan-600 dark:hover:text-cyan-400',
        getUrl: (url: string, title: string) =>
            `https://t.me/share/url?url=${encodeURIComponent(url)}&text=${encodeURIComponent(title)}`,
    },
    {
        name: 'Email',
        icon: Mail,
        color: 'hover:bg-purple-500/10 hover:text-purple-600 dark:hover:text-purple-400',
        getUrl: (url: string, title: string, desc?: string) =>
            `mailto:?subject=${encodeURIComponent(title)}&body=${encodeURIComponent(`${desc || title}\n\n${url}`)}`,
    },
] as const

export function ShareButtons({ url, title, description }: ShareButtonsProps) {
    const [copied, setCopied] = useState(false)

    const handleCopy = async () => {
        try {
            await navigator.clipboard.writeText(url)
            setCopied(true)
            toast.success('Link copied!')
            setTimeout(() => setCopied(false), 2000)
        } catch {
            toast.error('Failed to copy link')
        }
    }

    return (
        <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-xs text-muted-foreground mr-1">Share:</span>
            {SHARE_CHANNELS.map((channel) => (
                <a
                    key={channel.name}
                    href={channel.getUrl(url, title, description)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium
                        text-muted-foreground transition-all duration-150 ${channel.color}`}
                    title={`Share on ${channel.name}`}
                >
                    <channel.icon className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">{channel.name}</span>
                </a>
            ))}
            <button
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium
                    text-muted-foreground transition-all duration-150
                    hover:bg-primary/10 hover:text-primary"
                title="Copy link"
            >
                {copied ? (
                    <Check className="w-3.5 h-3.5 text-green-500" />
                ) : (
                    <Copy className="w-3.5 h-3.5" />
                )}
                <span className="hidden sm:inline">{copied ? 'Copied' : 'Copy Link'}</span>
            </button>
        </div>
    )
}
