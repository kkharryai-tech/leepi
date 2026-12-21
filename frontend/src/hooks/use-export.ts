import { useState, useCallback } from 'react'
import api from '@/lib/api'
import { getErrorMessage } from '@/lib/error-utils'
import { trackEvent } from '@/lib/analytics'
import { ExportFormat } from '../components/shared/export-modal'

interface UseExportOptions {
    endpoint: string
    filename: string
}

export function useExport({ endpoint, filename }: UseExportOptions) {
    const [isExporting, setIsExporting] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const exportData = useCallback(async (format: ExportFormat) => {
        setIsExporting(true)
        setError(null)

        try {
            const response = await api.get(`${endpoint}?format=${format}`, {
                responseType: 'blob',
            })

            // Get the filename from content-disposition or use the provided one
            const contentDisposition = response.headers['content-disposition']
            let downloadFilename = `${filename}.${format}`
            if (contentDisposition) {
                const match = contentDisposition.match(/filename="?(.+)"?/)
                if (match) downloadFilename = match[1]
            }

            // Create blob and trigger download
            const blob = new Blob([response.data], { type: getMimeType(format) })
            const url = window.URL.createObjectURL(blob)
            const link = document.createElement('a')
            link.href = url
            link.setAttribute('download', downloadFilename)
            document.body.appendChild(link)
            link.click()
            link.remove()
            window.URL.revokeObjectURL(url)
            trackEvent('export_downloaded', { format })
        } catch (err: any) {
            const message = getErrorMessage(err, 'Export failed')
            setError(message)
            throw new Error(message)
        } finally {
            setIsExporting(false)
        }
    }, [endpoint, filename])

    return { exportData, isExporting, error }
}

function getMimeType(format: ExportFormat): string {
    switch (format) {
        case 'csv': return 'text/csv'
        case 'pdf': return 'application/pdf'
        case 'json': return 'application/json'
        default: return 'application/octet-stream'
    }
}
