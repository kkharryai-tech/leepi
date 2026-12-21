'use client'

import { useState } from 'react'
import { Code, Check, Copy } from 'lucide-react'
import { toast } from 'sonner'

interface EmbedCodeProps {
    token: string
}

export function EmbedCode({ token }: EmbedCodeProps) {
    const [open, setOpen] = useState(false)
    const [copied, setCopied] = useState(false)

    const embedCode = `<iframe src="https://leepi.ai/share/${token}/embed" width="100%" height="600" frameborder="0" style="border-radius:12px;border:1px solid #333"></iframe>`

    const handleCopy = async () => {
        try {
            await navigator.clipboard.writeText(embedCode)
            setCopied(true)
            toast.success('Embed code copied!')
            setTimeout(() => setCopied(false), 2000)
        } catch {
            toast.error('Failed to copy embed code')
        }
    }

    return (
        <div className="relative">
            <button
                onClick={() => setOpen(!open)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium
                    border border-border text-muted-foreground hover:text-foreground
                    hover:bg-accent/50 transition-colors"
            >
                <Code className="w-3.5 h-3.5" />
                Embed
            </button>

            {open && (
                <div className="absolute bottom-full mb-2 right-0 w-80 p-3 rounded-xl border border-border
                    bg-card shadow-lg z-50 space-y-2">
                    <p className="text-xs font-medium text-foreground">Embed this nano-app</p>
                    <div className="relative">
                        <pre className="text-[10px] text-muted-foreground bg-muted p-2 rounded-lg overflow-x-auto
                            whitespace-pre-wrap break-all max-h-24">
                            {embedCode}
                        </pre>
                        <button
                            onClick={handleCopy}
                            className="absolute top-1 right-1 p-1 rounded bg-background/80 hover:bg-background
                                transition-colors"
                        >
                            {copied ? (
                                <Check className="w-3 h-3 text-green-500" />
                            ) : (
                                <Copy className="w-3 h-3 text-muted-foreground" />
                            )}
                        </button>
                    </div>
                    <p className="text-[10px] text-muted-foreground">
                        Paste this code into your website, blog, or Notion page.
                    </p>
                </div>
            )}
        </div>
    )
}
