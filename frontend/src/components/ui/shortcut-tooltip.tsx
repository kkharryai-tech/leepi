/**
 * ShortcutTooltip — Wraps a button to show a keyboard shortcut hint on hover.
 *
 * Uses Radix UI Tooltip. Shows formatted shortcut string (e.g. "⌘+⇧+S").
 */

import * as Tooltip from '@radix-ui/react-tooltip'
import { formatShortcut } from '@/hooks/use-hotkey'

interface ShortcutTooltipProps {
    shortcut: string
    children: React.ReactNode
    label?: string
    side?: 'top' | 'bottom' | 'left' | 'right'
}

export function ShortcutTooltip({ shortcut, children, label, side = 'bottom' }: ShortcutTooltipProps) {
    return (
        <Tooltip.Provider delayDuration={400}>
            <Tooltip.Root>
                <Tooltip.Trigger asChild>
                    {children}
                </Tooltip.Trigger>
                <Tooltip.Portal>
                    <Tooltip.Content
                        side={side}
                        sideOffset={6}
                        className="z-50 px-2.5 py-1.5 rounded-lg bg-foreground text-background text-xs font-medium shadow-lg animate-in fade-in-0 zoom-in-95"
                    >
                        {label && <span className="mr-1.5">{label}</span>}
                        <kbd className="font-mono text-[11px] opacity-70">{formatShortcut(shortcut)}</kbd>
                        <Tooltip.Arrow className="fill-foreground" />
                    </Tooltip.Content>
                </Tooltip.Portal>
            </Tooltip.Root>
        </Tooltip.Provider>
    )
}
