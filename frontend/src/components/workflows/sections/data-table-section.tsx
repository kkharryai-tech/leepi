'use client'

import React, { useCallback, useState } from 'react'
import { toast } from 'sonner'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import {
    Table,
    TableHeader,
    TableBody,
    TableRow,
    TableHead,
    TableCell,
} from '@/components/ui/table'
import { Plus, Trash2 } from 'lucide-react'
import type { SectionProps, TableData } from './types'

/**
 * Renders a data table with headers and rows.
 * When onUpdate is provided (nano-app mode), cells are editable and rows can be added/deleted.
 */
export const DataTableSection = React.memo(function DataTableSection({ section, onUpdate }: SectionProps) {
    const data = section.data as TableData
    const headers = data.headers || []
    const rows = data.rows || []
    const highlightRows = new Set(data.highlight_rows || [])
    const MAX_ROWS = 500
    const [editingCell, setEditingCell] = useState<{ row: number; col: number } | null>(null)
    // #20: Track edit value separately to avoid stale closure on dual blur
    const [editValue, setEditValue] = useState('')

    // #5: Sanitize HTML tags to prevent XSS in stored/shared content
    const sanitize = (val: string) => val.replace(/[<>]/g, '')

    const handleCellChange = useCallback((rowIdx: number, colIdx: number, value: string) => {
        if (!onUpdate) return
        const safe = sanitize(value)
        const newRows = rows.map((row, ri) =>
            ri === rowIdx ? row.map((cell, ci) => ci === colIdx ? safe : cell) : [...row]
        )
        onUpdate(section.id, { ...data, rows: newRows })
        setEditingCell(null)
    }, [onUpdate, rows, data, section.id])

    const handleAddRow = useCallback(() => {
        if (!onUpdate) return
        // #14: Max row limit
        if (rows.length >= MAX_ROWS) {
            toast.error(`Maximum ${MAX_ROWS} rows reached`)
            return
        }
        const newRow = headers.map(() => '')
        onUpdate(section.id, { ...data, rows: [...rows, newRow] })
    }, [onUpdate, headers, rows, data, section.id])

    const handleDeleteRow = useCallback((rowIdx: number) => {
        if (!onUpdate) return
        // #21: Confirmation before delete
        if (!window.confirm('Delete this row?')) return
        const newRows = rows.filter((_, i) => i !== rowIdx)
        onUpdate(section.id, { ...data, rows: newRows })
    }, [onUpdate, rows, data, section.id])

    return (
        <Card>
            <CardHeader className="pb-2">
                <div className="flex items-center justify-between">
                    <CardTitle className="text-base font-semibold">{section.title}</CardTitle>
                    {onUpdate && (
                        <button
                            onClick={handleAddRow}
                            className="flex items-center gap-1 text-xs text-primary hover:text-primary/80 font-medium transition-colors"
                        >
                            <Plus className="h-3.5 w-3.5" /> Add Row
                        </button>
                    )}
                </div>
            </CardHeader>
            <CardContent>
                <div className="overflow-x-auto max-h-[400px] overflow-y-auto rounded-md border border-border">
                    <Table>
                        <TableHeader>
                            <TableRow className="bg-muted/50 sticky top-0 z-10 bg-card">
                                {headers.map((header, i) => (
                                    <TableHead key={i} className="text-xs font-semibold tracking-wide">
                                        {header.replace(/_/g, ' ')}
                                    </TableHead>
                                ))}
                                {onUpdate && (
                                    <TableHead className="w-8" />
                                )}
                            </TableRow>
                        </TableHeader>
                        <TableBody>
                            {rows.map((row, rowIdx) => (
                                <TableRow
                                    key={rowIdx}
                                    className={`hover:bg-accent/50 transition-colors odd:bg-muted/30 ${
                                        highlightRows.has(rowIdx)
                                            ? 'bg-yellow-50 dark:bg-yellow-900/10'
                                            : ''
                                    }`}
                                >
                                    {row.map((cell, cellIdx) => (
                                        <TableCell
                                            key={cellIdx}
                                            className={`text-sm ${onUpdate ? 'cursor-text' : ''}`}
                                            onClick={() => {
                                                if (!onUpdate) return
                                                setEditValue(cell)
                                                setEditingCell({ row: rowIdx, col: cellIdx })
                                            }}
                                        >
                                            {onUpdate && editingCell?.row === rowIdx && editingCell?.col === cellIdx ? (
                                                <input
                                                    autoFocus
                                                    value={editValue}
                                                    onChange={(e) => setEditValue(e.target.value)}
                                                    className="w-full bg-transparent border-b border-primary outline-none text-sm"
                                                    onBlur={() => handleCellChange(rowIdx, cellIdx, editValue)}
                                                    onKeyDown={(e) => {
                                                        if (e.key === 'Enter') handleCellChange(rowIdx, cellIdx, editValue)
                                                        if (e.key === 'Escape') setEditingCell(null)
                                                    }}
                                                />
                                            ) : (
                                                cell
                                            )}
                                        </TableCell>
                                    ))}
                                    {onUpdate && (
                                        <TableCell className="w-8 p-1">
                                            <button
                                                onClick={() => handleDeleteRow(rowIdx)}
                                                className="text-muted-foreground hover:text-destructive transition-colors p-1"
                                                title="Delete row"
                                            >
                                                <Trash2 className="h-3.5 w-3.5" />
                                            </button>
                                        </TableCell>
                                    )}
                                </TableRow>
                            ))}
                            {rows.length === 0 && (
                                <TableRow>
                                    <TableCell
                                        colSpan={(headers.length || 1) + (onUpdate ? 1 : 0)}
                                        className="text-center text-muted-foreground text-sm py-6"
                                    >
                                        {onUpdate ? 'No data yet — click "Add Row" to start' : 'No data available'}
                                    </TableCell>
                                </TableRow>
                            )}
                        </TableBody>
                    </Table>
                </div>
                {data.footer && (
                    <p className="text-xs text-muted-foreground mt-2">{data.footer}</p>
                )}
            </CardContent>
        </Card>
    )
})
