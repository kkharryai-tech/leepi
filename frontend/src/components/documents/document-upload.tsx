import { useCallback, useMemo, useState } from 'react'
import { useDropzone, FileRejection } from 'react-dropzone'
import { useRouter } from 'next/navigation'
import { useDocuments } from '@/stores/documents-store'
import { useUploadLimitsQuery } from '@/hooks/queries/use-documents-queries'
import { useUploadDocument, useIngestUrl } from '@/hooks/mutations/use-document-mutations'
import { useAuth } from '@/stores/auth-store'
import { Card } from '@/components/ui/card'
import {
    Upload,
    FileText,
    FileSpreadsheet,
    Image as ImageIcon,
    File as FileIcon,
    CheckCircle,
    AlertCircle,
    Info,
    Link,
    X,
    Music,
    Video,
    Lock
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { Button } from '@/components/ui/button'
import { toast } from 'sonner'
import { UrlInput } from './url-input'

const ACCEPTED_TYPES: Record<string, string[]> = {
    'application/pdf': ['.pdf'],
    'text/plain': ['.txt', '.md', '.csv', '.yaml', '.yml'],
    'text/html': ['.html', '.htm'],
    'text/css': ['.css'],
    'application/json': ['.json'],
    'application/xml': ['.xml'],
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': ['.docx'],
    'application/msword': ['.doc'],
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': ['.xlsx'],
    'application/vnd.ms-excel': ['.xls'],
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': ['.pptx'],
    'application/vnd.ms-powerpoint': ['.ppt'],
    'image/png': ['.png'],
    'image/jpeg': ['.jpg', '.jpeg'],
    'image/gif': ['.gif'],
    'image/bmp': ['.bmp'],
    'image/tiff': ['.tiff'],
    'image/webp': ['.webp'],
    'audio/mpeg': ['.mp3'],
    'audio/wav': ['.wav'],
    'audio/x-wav': ['.wav'],
    'audio/mp4': ['.m4a'],
    'audio/ogg': ['.ogg'],
    'audio/flac': ['.flac'],
    'video/mp4': ['.mp4'],
    'video/webm': ['.webm'],
    'video/quicktime': ['.mov'],
    'video/x-msvideo': ['.avi'],
}

function getFileIcon(filename: string) {
    const ext = filename.split('.').pop()?.toLowerCase()
    switch (ext) {
        case 'pdf': return <FileText className="w-4 h-4 text-red-400" />
        case 'xlsx': case 'xls': case 'csv': return <FileSpreadsheet className="w-4 h-4 text-green-400" />
        case 'png': case 'jpg': case 'jpeg': return <ImageIcon className="w-4 h-4 text-primary" />
        case 'doc': case 'docx': case 'txt': return <FileText className="w-4 h-4 text-primary" />
        case 'mp3': case 'wav': case 'm4a': case 'ogg': case 'flac': return <Music className="w-4 h-4 text-green-500" />
        case 'mp4': case 'webm': case 'mov': case 'avi': return <Video className="w-4 h-4 text-blue-500" />
        default: return <FileIcon className="w-4 h-4 text-muted-foreground" />
    }
}

function formatSize(bytes: number) {
    if (bytes < 1024) return `${bytes} B`
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function DocumentUpload() {
    const { isAuthenticated } = useAuth()
    const router = useRouter()
    const { uploadQueue, urlIngesting } = useDocuments()
    const { data: uploadLimits } = useUploadLimitsQuery()
    const uploadMutation = useUploadDocument()
    const ingestUrlMutation = useIngestUrl()
    const [activeTab, setActiveTab] = useState<'files' | 'url'>('files')

    // Anon block — require auth to upload
    if (!isAuthenticated) {
        return (
            <div className="border-2 border-dashed border-border rounded-xl p-8 text-center space-y-4">
                <div className="mx-auto p-4 rounded-full bg-muted w-fit">
                    <Lock className="w-8 h-8 text-muted-foreground" />
                </div>
                <div className="space-y-1">
                    <p className="text-lg font-semibold text-foreground">
                        Sign up free to upload sources
                    </p>
                    <p className="text-sm text-muted-foreground max-w-sm mx-auto">
                        Create an account to upload documents, images, audio & video — all automatically analyzed and searchable with AI.
                    </p>
                </div>
                <div className="flex gap-3 justify-center">
                    <Button onClick={() => router.push('/register')}>
                        Create free account
                    </Button>
                    <Button variant="ghost" onClick={() => router.push('/login')}>
                        Sign in
                    </Button>
                </div>
            </div>
        )
    }

    // Dynamic limits from API (fallback to free tier defaults)
    const maxFiles = uploadLimits?.maxFilesPerUpload ?? 3
    const maxSize = uploadLimits?.maxUploadSizeBytes ?? (5 * 1024 * 1024)
    const tierName = uploadLimits?.tier ?? 'Free'

    const onDrop = useCallback((acceptedFiles: File[], rejections: FileRejection[]) => {
        acceptedFiles.forEach(file => uploadMutation.mutate({ file }))

        let tooManyShown = false
        rejections.forEach(r => {
            const codes = r.errors.map(e => e.code)
            if (codes.includes('too-many-files') && !tooManyShown) {
                tooManyShown = true
                const next = uploadLimits?.nextTier
                toast.error('Too many files', {
                    description: next
                        ? `Upload up to ${maxFiles} files at a time on ${tierName}. Upgrade to ${next.name} for ${next.maxFilesPerUpload}.`
                        : `Upload up to ${maxFiles} files at a time on the ${tierName} plan.`,
                })
            } else if (codes.includes('file-too-large')) {
                toast.error(`"${r.file.name}" is too large`, {
                    description: `Max ${formatSize(maxSize)} on ${tierName}. Your file is ${formatSize(r.file.size)}.`,
                })
            } else if (codes.includes('file-invalid-type')) {
                toast.error(`"${r.file.name}" — unsupported file type`)
            } else if (!codes.includes('too-many-files')) {
                toast.error(`"${r.file.name}" could not be uploaded`, {
                    description: r.errors.map(e => e.message).join('. '),
                })
            }
        })
    }, [uploadMutation, uploadLimits, maxFiles, maxSize, tierName])

    const { getRootProps, getInputProps, isDragActive, isDragReject } = useDropzone({
        onDrop,
        accept: ACCEPTED_TYPES,
        maxSize,
        maxFiles,
    })

    const activeUploads = useMemo(() =>
        uploadQueue.filter(q => q.status === 'uploading' || q.status === 'pending'),
        [uploadQueue]
    )

    const handleIngestUrl = useCallback(async (url: string) => {
        await ingestUrlMutation.mutateAsync({ url })
    }, [ingestUrlMutation])

    return (
        <div className="space-y-4">
            {/* Tab Toggle */}
            <div className="flex gap-1 p-1 bg-muted rounded-lg w-fit">
                <button
                    onClick={() => setActiveTab('files')}
                    className={cn(
                        "px-3 py-1.5 text-sm font-medium rounded-md transition-colors",
                        activeTab === 'files'
                            ? "bg-background text-foreground shadow-sm"
                            : "text-muted-foreground hover:text-foreground"
                    )}
                >
                    <Upload className="w-3.5 h-3.5 inline mr-1.5" />
                    Files
                </button>
                <button
                    onClick={() => setActiveTab('url')}
                    className={cn(
                        "px-3 py-1.5 text-sm font-medium rounded-md transition-colors",
                        activeTab === 'url'
                            ? "bg-background text-foreground shadow-sm"
                            : "text-muted-foreground hover:text-foreground"
                    )}
                >
                    <Link className="w-3.5 h-3.5 inline mr-1.5" />
                    URL
                </button>
            </div>

            {/* URL Input */}
            {activeTab === 'url' && (
                <div className="space-y-2">
                    <p className="text-sm text-muted-foreground">
                        Paste a web page URL or YouTube link to ingest its content as a source.
                    </p>
                    <UrlInput onIngested={handleIngestUrl} loading={urlIngesting} />
                </div>
            )}

            {/* Drop Zone */}
            {activeTab === 'files' && <div
                {...getRootProps()}
                className={cn(
                    "relative border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-300",
                    "hover:border-primary hover:bg-primary/10",
                    isDragActive && !isDragReject && "border-primary bg-primary/10 scale-[1.02]",
                    isDragReject && "border-destructive bg-red-500/10",
                    !isDragActive && "border-border bg-card"
                )}
            >
                <input {...getInputProps()} data-testid="dropzone-input" />
                <div className="flex flex-col items-center gap-3">
                    <div className={cn(
                        "p-4 rounded-full transition-colors",
                        isDragActive ? "bg-primary/20" : "bg-muted"
                    )}>
                        <Upload className={cn(
                            "w-8 h-8 transition-colors",
                            isDragActive ? "text-primary" : "text-muted-foreground"
                        )} />
                    </div>
                    <div className="space-y-1">
                        <p className="text-base font-medium text-foreground">
                            {isDragReject ? "Unsupported file type" :
                                isDragActive ? "Drop files here" :
                                    "Drag & drop files, or click to browse"}
                        </p>
                        <p className="text-sm text-muted-foreground">
                            Documents, images, audio & video — all automatically transcribed and searchable
                            {uploadLimits?.isEnterprise
                                ? ' \u2022 Enterprise plan'
                                : ` \u2022 Max ${formatSize(maxSize)} \u2022 ${maxFiles} files per upload`
                            }
                        </p>
                    </div>
                </div>
            </div>}

            {/* Tier Nudge */}
            {uploadLimits && (
                <div className="rounded-lg border border-border bg-muted/30 px-4 py-3 flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2">
                        <Info className="w-4 h-4 text-muted-foreground shrink-0" />
                        {uploadLimits.isEnterprise ? (
                            <p className="text-sm text-muted-foreground">
                                <span className="font-medium">Enterprise</span> plan — custom limits.
                                Contact support to adjust.
                            </p>
                        ) : (
                            <p className="text-sm text-muted-foreground">
                                <span className="font-medium">{uploadLimits.tier}</span> plan
                                — {uploadLimits.maxFilesPerUpload} files per upload,{' '}
                                {formatSize(uploadLimits.maxUploadSizeBytes)} each.{' '}
                                {uploadLimits.documentsRemaining} of {uploadLimits.maxDocuments} sources remaining.
                            </p>
                        )}
                    </div>
                    {uploadLimits.nextTier && (
                        <Button variant="ghost" size="sm" className="text-primary text-xs shrink-0"
                            onClick={() => window.location.href = '/settings'}>
                            Upgrade to {uploadLimits.nextTier.name} →
                        </Button>
                    )}
                    {!uploadLimits.nextTier && !uploadLimits.isEnterprise && (
                        <span className="text-xs text-muted-foreground shrink-0 italic">
                            Need more? Contact us →
                        </span>
                    )}
                </div>
            )}

            {/* Upload Queue */}
            {uploadQueue.length > 0 && (
                <div className="space-y-2">
                    <p className="text-sm font-medium text-muted-foreground">
                        {activeUploads.length > 0 ? `Uploading ${activeUploads.length} file(s)...` : 'Recent uploads'}
                    </p>
                    {uploadQueue.map((item, index) => (
                        <Card key={index} className="p-3 flex items-center gap-3 bg-card border">
                            <div className="p-2 rounded-lg bg-muted">
                                {getFileIcon(item.file.name)}
                            </div>
                            <div className="flex-1 min-w-0">
                                <div className="flex items-center justify-between mb-1">
                                    <p className="text-sm font-medium truncate text-foreground">
                                        {item.file.name}
                                    </p>
                                    <span className="text-xs text-muted-foreground ml-2">
                                        {formatSize(item.file.size)}
                                    </span>
                                </div>
                                <div className="h-1.5 w-full bg-muted rounded-full overflow-hidden">
                                    <div
                                        className={cn(
                                            "h-full transition-all duration-300 rounded-full",
                                            item.status === 'error' ? "bg-destructive" :
                                                item.status === 'completed' ? "bg-green-500" :
                                                    "bg-primary"
                                        )}
                                        style={{ width: `${item.progress}%` }}
                                    />
                                </div>
                                {item.status === 'error' && item.error && (
                                    <p className="text-xs text-destructive mt-1 truncate">{item.error}</p>
                                )}
                            </div>
                            <div className="flex-shrink-0">
                                {item.status === 'completed' && <CheckCircle className="w-5 h-5 text-green-500" />}
                                {item.status === 'error' && <AlertCircle className="w-5 h-5 text-destructive" />}
                                {item.status === 'uploading' && (
                                    <span className="text-xs text-primary font-medium">{item.progress}%</span>
                                )}
                            </div>
                        </Card>
                    ))}
                </div>
            )}
        </div>
    )
}
