'use client'

import React from 'react'
import { AlertTriangle, Info, CheckCircle2, XCircle } from 'lucide-react'
import type { SectionProps, AlertData } from './types'

/** Map alert variant to icon, colors, and border. */
const VARIANT_CONFIG = {
    info: {
        Icon: Info,
        bg: 'bg-blue-50 dark:bg-blue-950/30',
        border: 'border-blue-200 dark:border-blue-800',
        iconColor: 'text-blue-500 dark:text-blue-400',
        textColor: 'text-blue-800 dark:text-blue-200',
    },
    warning: {
        Icon: AlertTriangle,
        bg: 'bg-amber-50 dark:bg-amber-950/30',
        border: 'border-amber-200 dark:border-amber-800',
        iconColor: 'text-amber-500 dark:text-amber-400',
        textColor: 'text-amber-800 dark:text-amber-200',
    },
    success: {
        Icon: CheckCircle2,
        bg: 'bg-green-50 dark:bg-green-950/30',
        border: 'border-green-200 dark:border-green-800',
        iconColor: 'text-green-500 dark:text-green-400',
        textColor: 'text-green-800 dark:text-green-200',
    },
    error: {
        Icon: XCircle,
        bg: 'bg-red-50 dark:bg-red-950/30',
        border: 'border-red-200 dark:border-red-800',
        iconColor: 'text-red-500 dark:text-red-400',
        textColor: 'text-red-800 dark:text-red-200',
    },
}

/**
 * Renders a colored alert/warning banner.
 * Used for allergy alerts, drug interactions, risk flags, critical items.
 */
export const AlertSection = React.memo(function AlertSection({ section }: SectionProps) {
    const data = section.data as AlertData
    const config = VARIANT_CONFIG[data.variant] || VARIANT_CONFIG.info

    return (
        <div className={`rounded-lg border p-4 ${config.bg} ${config.border}`} role="alert">
            <div className="flex items-start gap-3">
                <config.Icon className={`h-5 w-5 mt-0.5 shrink-0 ${config.iconColor}`} />
                <div className="flex-1 min-w-0">
                    <h4 className={`text-sm font-semibold ${config.textColor}`}>
                        {section.title}
                    </h4>
                    <p className={`text-sm mt-1 ${config.textColor}`}>
                        {data.message}
                    </p>
                    {data.details && (
                        <p className={`text-xs mt-1.5 opacity-80 ${config.textColor}`}>
                            {data.details}
                        </p>
                    )}
                </div>
            </div>
        </div>
    )
})
