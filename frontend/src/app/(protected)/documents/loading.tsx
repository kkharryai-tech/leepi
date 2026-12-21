export default function DocumentsLoading() {
    return (
        <div className="flex flex-col h-full animate-pulse">
            {/* Toolbar */}
            <div className="flex items-center gap-2 px-4 py-2 border-b border-border">
                <div className="h-9 w-9 bg-muted rounded-lg" />
                <div className="h-9 flex-1 max-w-xs bg-muted rounded-lg" />
                <div className="h-9 w-20 bg-muted rounded-full" />
                <div className="h-9 w-20 bg-muted rounded-full" />
                <div className="ml-auto h-9 w-9 bg-muted rounded-lg" />
                <div className="h-9 w-9 bg-muted rounded-lg" />
            </div>

            {/* Card grid */}
            <div className="flex-1 p-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {Array.from({ length: 6 }).map((_, i) => (
                        <div key={i} className="rounded-xl border border-border bg-card p-4 space-y-3">
                            <div className="flex items-center gap-3">
                                <div className="h-10 w-10 bg-muted rounded-lg shrink-0" />
                                <div className="space-y-2 flex-1">
                                    <div className="h-4 bg-muted rounded w-[70%]" />
                                    <div className="h-3 bg-muted rounded w-[50%]" />
                                </div>
                            </div>
                            <div className="h-3 bg-muted rounded w-full" />
                            <div className="h-3 bg-muted rounded w-[60%]" />
                        </div>
                    ))}
                </div>
            </div>
        </div>
    )
}
