/**
 * Connector brand logos — official SVG icons for Google Drive, Notion, Slack.
 *
 * Usage:
 * ```tsx
 * <ConnectorLogo provider="google_drive" size={16} />
 * ```
 */

import React from 'react'
import { HardDrive } from 'lucide-react'

interface LogoProps {
    size?: number
    className?: string
}

export function GoogleDriveLogo({ size = 16, className }: LogoProps) {
    return (
        <svg width={size} height={size} viewBox="0 0 87.3 78" className={className} aria-hidden="true">
            <path d="M6.6 66.85L3.3 61.35L29.1 17.1H57.9L6.6 66.85Z" fill="#0066DA" />
            <path d="M29.1 78L6.6 66.85L29.1 17.1L51.6 28.25L29.1 78Z" fill="#00AC47" />
            <path d="M84 66.85L57.9 17.1H29.1L55.2 66.85H84Z" fill="#EA4335" />
            <path d="M84 66.85H55.2L29.1 78L51.6 66.85L84 66.85Z" fill="#00832D" />
            <path d="M51.6 28.25L29.1 17.1L57.9 17.1L51.6 28.25Z" fill="#2684FC" />
            <path d="M29.1 78L55.2 66.85L51.6 28.25L29.1 78Z" fill="#FFBA00" />
        </svg>
    )
}

export function NotionLogo({ size = 16, className }: LogoProps) {
    return (
        <svg width={size} height={size} viewBox="0 0 100 100" className={className} aria-hidden="true">
            <path
                d="M6.017 4.313l55.333-4.087c6.797-.583 8.543-.19 12.817 2.917l17.663 12.443c2.913 2.14 3.883 2.723 3.883 5.053v68.243c0 4.277-1.553 6.807-6.99 7.193L24.467 99.967c-4.08.193-6.023-.39-8.16-3.113L3.3 79.94c-2.333-3.113-3.3-5.443-3.3-8.167V11.113c0-3.497 1.553-6.413 6.017-6.8z"
                fill="#fff"
            />
            <path
                fillRule="evenodd"
                clipRule="evenodd"
                d="M61.35.227l-55.333 4.087C1.553 4.7 0 7.617 0 11.113v60.66c0 2.723.967 5.053 3.3 8.167l12.99 16.913c2.137 2.723 4.08 3.307 8.16 3.113l64.257-3.89c5.433-.387 6.99-2.917 6.99-7.193V20.64c0-2.21-.86-2.8-3.323-4.66L75.5 3.527 74.167 2.6c-2.59-1.883-4.643-2.777-7.79-2.777L61.35.227zm1.12 13.39c-1.027.117-1.263.143-1.867-.34l-7.28-5.63c-.583-.487-2.14-1.07-4.08-.877l-50.48 3.69c-1.75.193-2.137 1.167-2.137 2.04v61.047c0 1.07.39 1.75 1.557 1.85l56.907 3.307c3.693.193 5.247-.39 7.193-2.917l14.547-19.44c1.36-1.94 1.943-3.307 1.943-4.86V17.187c0-1.943-.777-3.277-3.107-3.277l-13.197.707zm-7.333 11.973c.583 2.527.39 5.053.39 7.777v42.187c0 2.527-.777 3.693-2.72 3.887L22.75 81.067c-2.137.193-3.11-.583-3.11-2.917V37.933c0-1.943.777-3.113 2.527-3.307l30.667-2.333c.387-.033.73-.03 1.303.297zm-2.667 8.34c0-1.36-.583-2.04-1.75-1.943l-23.527 1.75c-.777.097-1.167.583-1.167 1.557v37.133c0 1.167.583 1.75 1.557 1.75l22.333-1.36c1.167-.097 1.557-.777 1.557-1.943l-.003-37zm42.827-18.457v1.557c0 .777-.583 1.36-1.36 1.36H77.44c-.777 0-1.36-.583-1.36-1.36V14.62c0-.583.39-1.07.97-1.263l14.547-3.887c.777-.193 1.557.193 1.75.97l.35 1.39.003.003z"
                fill="#000"
            />
        </svg>
    )
}

export function SlackLogo({ size = 16, className }: LogoProps) {
    return (
        <svg width={size} height={size} viewBox="0 0 127 127" className={className} aria-hidden="true">
            <path d="M27.2 80c0 7.3-5.9 13.2-13.2 13.2S.8 87.3.8 80s5.9-13.2 13.2-13.2h13.2V80z" fill="#E01E5A" />
            <path d="M33.9 80c0-7.3 5.9-13.2 13.2-13.2s13.2 5.9 13.2 13.2v33c0 7.3-5.9 13.2-13.2 13.2s-13.2-5.9-13.2-13.2V80z" fill="#E01E5A" />
            <path d="M47.1 27.2c-7.3 0-13.2-5.9-13.2-13.2S39.8.8 47.1.8s13.2 5.9 13.2 13.2v13.2H47.1z" fill="#36C5F0" />
            <path d="M47.1 33.9c7.3 0 13.2 5.9 13.2 13.2s-5.9 13.2-13.2 13.2H14c-7.3 0-13.2-5.9-13.2-13.2s5.9-13.2 13.2-13.2h33.1z" fill="#36C5F0" />
            <path d="M99.9 47.1c0-7.3 5.9-13.2 13.2-13.2s13.2 5.9 13.2 13.2-5.9 13.2-13.2 13.2H99.9V47.1z" fill="#2EB67D" />
            <path d="M93.2 47.1c0 7.3-5.9 13.2-13.2 13.2s-13.2-5.9-13.2-13.2V14c0-7.3 5.9-13.2 13.2-13.2S93.2 6.7 93.2 14v33.1z" fill="#2EB67D" />
            <path d="M80 99.9c7.3 0 13.2 5.9 13.2 13.2s-5.9 13.2-13.2 13.2-13.2-5.9-13.2-13.2V99.9H80z" fill="#ECB22E" />
            <path d="M80 93.2c-7.3 0-13.2-5.9-13.2-13.2s5.9-13.2 13.2-13.2h33.1c7.3 0 13.2 5.9 13.2 13.2s-5.9 13.2-13.2 13.2H80z" fill="#ECB22E" />
        </svg>
    )
}

/** Dispatcher — renders the correct logo by provider name. */
export function ConnectorLogo({ provider, size = 16, className }: LogoProps & { provider: string }) {
    const testId = `connector-logo-${provider in LOGOS ? provider : 'fallback'}`

    return (
        <span data-testid={testId} className={className}>
            {provider in LOGOS
                ? LOGOS[provider]({ size })
                : <HardDrive size={size} className="text-muted-foreground" />}
        </span>
    )
}

const LOGOS: Record<string, (props: LogoProps) => React.ReactElement> = {
    google_drive: GoogleDriveLogo,
    notion: NotionLogo,
    slack: SlackLogo,
}
