export default function ChatLoading() {
    return (
        <div className="flex flex-col h-full">
            {/* Action bar */}
            <div className="animate-pulse border-b border-border px-4 py-2">
                <div className="h-10 bg-muted rounded-md w-full max-w-xl" />
            </div>

            {/* Messages area */}
            <div className="flex-1 overflow-hidden px-4 py-6 space-y-6 max-w-3xl mx-auto w-full">
                {/* Bot message (left) */}
                <div className="flex items-start gap-3 animate-pulse">
                    <div className="h-8 w-8 rounded-full bg-muted shrink-0" />
                    <div className="space-y-2 flex-1 max-w-[70%]">
                        <div className="h-4 bg-muted rounded w-full" />
                        <div className="h-4 bg-muted rounded w-[85%]" />
                        <div className="h-4 bg-muted rounded w-[60%]" />
                    </div>
                </div>

                {/* User message (right) */}
                <div className="flex items-start gap-3 justify-end animate-pulse">
                    <div className="space-y-2 max-w-[60%]">
                        <div className="h-4 bg-muted rounded w-full" />
                        <div className="h-4 bg-muted rounded w-[75%] ml-auto" />
                    </div>
                    <div className="h-8 w-8 rounded-full bg-muted shrink-0" />
                </div>

                {/* Bot message (left) */}
                <div className="flex items-start gap-3 animate-pulse">
                    <div className="h-8 w-8 rounded-full bg-muted shrink-0" />
                    <div className="space-y-2 flex-1 max-w-[70%]">
                        <div className="h-4 bg-muted rounded w-full" />
                        <div className="h-4 bg-muted rounded w-[90%]" />
                    </div>
                </div>
            </div>

            {/* Input skeleton */}
            <div className="animate-pulse border-t border-border px-4 py-3">
                <div className="max-w-3xl mx-auto">
                    <div className="h-12 bg-muted rounded-xl w-full" />
                </div>
            </div>
        </div>
    )
}
