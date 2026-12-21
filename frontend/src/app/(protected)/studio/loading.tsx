export default function StudioLoading() {
    return (
        <div className="h-full animate-pulse">
            <div className="w-full max-w-3xl mx-auto px-3 py-3 sm:px-6 sm:py-8">
                {/* Hero skeleton (title + subtitle) */}
                <div className="text-center space-y-3 mb-6">
                    <div className="h-7 bg-muted rounded w-48 mx-auto" />
                    <div className="h-4 bg-muted rounded w-64 mx-auto" />
                </div>

                {/* Input bar */}
                <div className="h-12 bg-muted rounded-xl w-full mb-8" />

                {/* NanoApps grid — 2 cols mobile, 3 sm, 4 lg */}
                <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 sm:gap-2 lg:grid-cols-4">
                    {Array.from({ length: 8 }).map((_, i) => (
                        <div key={i} className="rounded-lg border border-border bg-card p-3 space-y-2">
                            <div className="h-8 w-8 bg-muted rounded-md" />
                            <div className="h-3.5 bg-muted rounded w-[75%]" />
                            <div className="h-3 bg-muted rounded w-[90%]" />
                        </div>
                    ))}
                </div>
            </div>
        </div>
    )
}
