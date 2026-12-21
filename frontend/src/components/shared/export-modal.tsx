import { useState } from 'react'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter } from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { FileDown, FileSpreadsheet, FileText, Loader2 } from 'lucide-react'
import { cn } from '@/lib/utils'

export type ExportFormat = 'csv' | 'pdf' | 'json'

interface ExportModalProps {
    isOpen: boolean
    onClose: () => void
    onExport: (format: ExportFormat) => Promise<void>
    title?: string
    description?: string
    availableFormats?: ExportFormat[]
}

const FORMAT_CONFIG = {
    csv: {
        label: 'CSV',
        description: 'Spreadsheet format, works with Excel',
        icon: FileSpreadsheet,
        color: 'text-green-400',
    },
    pdf: {
        label: 'PDF',
        description: 'Printable document format',
        icon: FileText,
        color: 'text-red-400',
    },
    json: {
        label: 'JSON',
        description: 'Raw data format for developers',
        icon: FileDown,
        color: 'text-primary',
    },
}

export function ExportModal({
    isOpen,
    onClose,
    onExport,
    title = 'Export Data',
    description = 'Choose a format to export your data',
    availableFormats = ['csv', 'pdf', 'json'],
}: ExportModalProps) {
    const [selected, setSelected] = useState<ExportFormat>('csv')
    const [isExporting, setIsExporting] = useState(false)

    const handleExport = async () => {
        setIsExporting(true)
        try {
            await onExport(selected)
            onClose()
        } catch (error) {
            console.error('Export failed:', error)
        } finally {
            setIsExporting(false)
        }
    }

    return (
        <Dialog open={isOpen} onOpenChange={(open) => !open && onClose()}>
            <DialogContent className="bg-popover border sm:max-w-md">
                <DialogHeader>
                    <DialogTitle className="text-foreground">{title}</DialogTitle>
                    <p className="text-sm text-muted-foreground">{description}</p>
                </DialogHeader>

                <div className="space-y-3 py-4">
                    <Label className="text-muted-foreground">Format</Label>
                    <div className="grid gap-2">
                        {availableFormats.map((format) => {
                            const config = FORMAT_CONFIG[format]
                            const Icon = config.icon
                            return (
                                <button
                                    key={format}
                                    onClick={() => setSelected(format)}
                                    className={cn(
                                        "flex items-center gap-3 p-3 rounded-lg border transition-all text-left",
                                        selected === format
                                            ? "border-primary bg-primary/15"
                                            : "border-border bg-card hover:border-primary/50"
                                    )}
                                >
                                    <div className={cn("p-2 rounded-lg bg-muted", config.color)}>
                                        <Icon className="w-5 h-5" />
                                    </div>
                                    <div className="flex-1">
                                        <p className="font-medium text-foreground">{config.label}</p>
                                        <p className="text-xs text-muted-foreground">{config.description}</p>
                                    </div>
                                    <div className={cn(
                                        "w-4 h-4 rounded-full border-2 transition-colors",
                                        selected === format
                                            ? "border-primary bg-primary"
                                            : "border-muted-foreground"
                                    )} />
                                </button>
                            )
                        })}
                    </div>
                </div>

                <DialogFooter className="gap-2">
                    <Button
                        variant="outline"
                        onClick={onClose}
                        disabled={isExporting}
                    >
                        Cancel
                    </Button>
                    <Button
                        onClick={handleExport}
                        disabled={isExporting}
                    >
                        {isExporting ? (
                            <>
                                <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                                Exporting...
                            </>
                        ) : (
                            <>
                                <FileDown className="w-4 h-4 mr-2" />
                                Export
                            </>
                        )}
                    </Button>
                </DialogFooter>
            </DialogContent>
        </Dialog>
    )
}
