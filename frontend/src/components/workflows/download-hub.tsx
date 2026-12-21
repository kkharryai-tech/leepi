/**
 * DownloadHub — Unified dropdown for all workflow export formats.
 *
 * Used in: result-display, workflow-history-detail, share/[token] page.
 * Consolidates PDF/CSV/PPTX (server-side) and Plain Text (client-side)
 * into a single Radix DropdownMenu trigger.
 */

import { useState, useCallback } from 'react'
import { Download, FileText, Table2, Presentation, FileType, Loader2 } from 'lucide-react'
import { toast } from 'sonner'
import {
    DropdownMenu,
    DropdownMenuTrigger,
    DropdownMenuContent,
    DropdownMenuItem,
    DropdownMenuSeparator,
    DropdownMenuLabel,
} from '@/components/ui/dropdown-menu'
import { workflowApi, type OutputSection } from '@/lib/workflow-api'

/** Convert structured sections to a human-readable plain text export. */
function buildTextExport(data: Record<string, any>, sections: OutputSection[] | null): string {
    const lines: string[] = ['WORKFLOW RESULT', '='.repeat(60), '']
    if (sections && sections.length > 0) {
        for (const s of sections) {
            lines.push(`## ${s.title}`)
            const d = s.data as Record<string, any> | undefined
            if (!d) { lines.push(''); continue }
            if (s.type === 'text' || s.type === 'header') lines.push(d.content || '')
            else if (s.type === 'key_value') (d.items || []).forEach((i: any) => lines.push(`  ${i.label}: ${i.value}`))
            else if (s.type === 'table') {
                if (d.headers) lines.push(d.headers.join(' | '))
                ;(d.rows || []).forEach((r: string[]) => lines.push(r.join(' | ')))
            }
            else if (s.type === 'metric') lines.push(`  ${d.label}: ${d.value}`)
            else if (s.type === 'list') (d.items || []).forEach((i: any) => lines.push(`  - ${i.text}`))
            else if (s.type === 'alert') lines.push(`  [${d.variant}] ${d.message}`)
            else if (s.type === 'checklist') {
                lines.push(`  ${d.passed || 0}/${d.total || 0} passed`)
                ;(d.items || []).forEach((i: any) => lines.push(`  [${i.passed ? 'PASS' : 'FAIL'}] ${i.requirement}`))
            }
            else if (s.type === 'chart_bar') (d.series || []).forEach((i: any) => lines.push(`  ${i.name}: ${i.value}`))
            else if (s.type === 'chart_pie') (d.slices || []).forEach((i: any) => lines.push(`  ${i.name}: ${i.value}`))
            else lines.push(JSON.stringify(d, null, 2))
            lines.push('')
        }
    } else {
        for (const [step, val] of Object.entries(data)) {
            if (step.startsWith('_') || step === 'query' || step === 'document_ids') continue
            lines.push(`## ${step.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())}`)
            lines.push(typeof val === 'string' ? val : JSON.stringify(val, null, 2).slice(0, 2000))
            lines.push('')
        }
    }
    return lines.join('\n')
}

/** Trigger a browser download from in-memory content. */
function downloadBlob(content: string, filename: string, mimeType: string): void {
    const blob = new Blob([content], { type: mimeType })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = filename
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
}

interface DownloadHubProps {
    /** Execution ID for server-side exports. */
    executionId?: string | null
    /** Whether structured sections exist (enables PDF/CSV/PPTX). */
    hasSections: boolean
    /** Raw result data for client-side TXT export. */
    data?: Record<string, any>
    /** Structured sections for TXT export. */
    sections?: OutputSection[] | null
    /** Share token for public export endpoints (replaces executionId auth). */
    shareToken?: string
    /** Workflow name for filenames. */
    workflowName?: string
    /** Fire confetti on successful download. */
    onSuccess?: () => void
}

type ExportFormat = 'pdf' | 'csv' | 'pptx' | 'txt'

export function DownloadHub({
    executionId,
    hasSections,
    data,
    sections,
    shareToken,
    workflowName,
    onSuccess,
}: DownloadHubProps) {
    const [loading, setLoading] = useState<ExportFormat | null>(null)

    const namePrefix = workflowName?.replace(/_/g, '-') || 'workflow'
    const dateStr = new Date().toISOString().slice(0, 10)

    const handleExport = useCallback(async (format: ExportFormat) => {
        setLoading(format)
        try {
            const filename = `${namePrefix}-${dateStr}.${format}`

            if (format === 'txt') {
                if (!data) throw new Error('No data for text export')
                const text = buildTextExport(data, sections ?? null)
                downloadBlob(text, filename, 'text/plain')
            } else if (shareToken) {
                // Public shared exports
                if (format === 'pdf') await workflowApi.exportSharedPdf(shareToken, filename)
                else if (format === 'csv') await workflowApi.exportSharedCsv(shareToken, filename)
                else if (format === 'pptx') await workflowApi.exportSharedPptx(shareToken, filename)
            } else if (executionId) {
                // Authenticated exports
                if (format === 'pdf') await workflowApi.exportPdf(executionId, filename)
                else if (format === 'csv') await workflowApi.exportCsv(executionId, filename)
                else if (format === 'pptx') await workflowApi.exportPptx(executionId, filename)
            }

            toast.success(`${format.toUpperCase()} downloaded`)
            onSuccess?.()
        } catch {
            toast.error(`${format.toUpperCase()} export failed`)
        } finally {
            setLoading(null)
        }
    }, [executionId, shareToken, data, sections, namePrefix, dateStr, onSuccess])

    const canExportBinary = hasSections && (!!executionId || !!shareToken)
    const canExportTxt = !!data

    // Nothing to export at all
    if (!canExportBinary && !canExportTxt) return null

    return (
        <DropdownMenu>
            <DropdownMenuTrigger asChild>
                <button
                    className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg
                               text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
                    data-testid="download-hub-trigger"
                >
                    {loading ? (
                        <Loader2 size={12} className="animate-spin" />
                    ) : (
                        <Download size={12} />
                    )}
                    Download
                </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start" className="w-44">
                {canExportBinary && (
                    <>
                        <DropdownMenuLabel className="text-[10px] text-muted-foreground font-normal">
                            Export as
                        </DropdownMenuLabel>
                        <DropdownMenuItem
                            onClick={() => handleExport('pdf')}
                            disabled={loading === 'pdf'}
                            data-testid="download-pdf"
                        >
                            {loading === 'pdf' ? (
                                <Loader2 size={14} className="mr-2 animate-spin" />
                            ) : (
                                <FileText size={14} className="mr-2 text-red-400" />
                            )}
                            PDF
                        </DropdownMenuItem>
                        <DropdownMenuItem
                            onClick={() => handleExport('csv')}
                            disabled={loading === 'csv'}
                            data-testid="download-csv"
                        >
                            {loading === 'csv' ? (
                                <Loader2 size={14} className="mr-2 animate-spin" />
                            ) : (
                                <Table2 size={14} className="mr-2 text-green-400" />
                            )}
                            CSV
                        </DropdownMenuItem>
                        <DropdownMenuItem
                            onClick={() => handleExport('pptx')}
                            disabled={loading === 'pptx'}
                            data-testid="download-pptx"
                        >
                            {loading === 'pptx' ? (
                                <Loader2 size={14} className="mr-2 animate-spin" />
                            ) : (
                                <Presentation size={14} className="mr-2 text-blue-400" />
                            )}
                            PPTX
                        </DropdownMenuItem>
                    </>
                )}
                {canExportBinary && canExportTxt && <DropdownMenuSeparator />}
                {canExportTxt && (
                    <DropdownMenuItem
                        onClick={() => handleExport('txt')}
                        disabled={loading === 'txt'}
                        data-testid="download-txt"
                    >
                        {loading === 'txt' ? (
                            <Loader2 size={14} className="mr-2 animate-spin" />
                        ) : (
                            <FileType size={14} className="mr-2 text-muted-foreground" />
                        )}
                        Plain Text
                    </DropdownMenuItem>
                )}
            </DropdownMenuContent>
        </DropdownMenu>
    )
}
