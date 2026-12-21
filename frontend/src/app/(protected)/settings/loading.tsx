export default function SettingsLoading() {
    return (
        <div className="flex flex-col md:flex-row h-full animate-pulse">
            {/* Desktop sidebar */}
            <div className="hidden md:block w-60 border-r border-border bg-card/50 p-4 shrink-0 space-y-4">
                <div className="h-6 bg-muted rounded w-24 mx-3 mb-6" />
                {Array.from({ length: 3 }).map((_, i) => (
                    <div key={i} className="h-9 bg-muted rounded-lg w-full" />
                ))}
            </div>

            {/* Mobile tab bar */}
            <div className="md:hidden border-b border-border shrink-0">
                <div className="flex gap-2 px-4 py-2">
                    {Array.from({ length: 4 }).map((_, i) => (
                        <div key={i} className="h-9 bg-muted rounded-lg w-20 shrink-0" />
                    ))}
                </div>
            </div>

            {/* Content area */}
            <div className="flex-1 p-3 sm:p-4 md:p-8">
                <div className="max-w-4xl space-y-6">
                    {/* Section title */}
                    <div className="h-6 bg-muted rounded w-32" />

                    {/* Form fields */}
                    {Array.from({ length: 3 }).map((_, i) => (
                        <div key={i} className="space-y-2">
                            <div className="h-4 bg-muted rounded w-24" />
                            <div className="h-10 bg-muted rounded-lg w-full max-w-md" />
                        </div>
                    ))}

                    {/* Save button */}
                    <div className="h-10 bg-muted rounded-lg w-24" />
                </div>
            </div>
        </div>
    )
}
