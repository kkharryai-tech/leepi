import { LeepiLogo } from '@/components/ui/leepi-logo'

export default function Loading() {
    return (
        <div className="min-h-screen bg-background flex items-center justify-center">
            <div className="text-center space-y-4">
                <div className="mx-auto animate-pulse">
                    <LeepiLogo size="md" />
                </div>
                <div className="space-y-2">
                    <div className="h-3 w-48 rounded bg-muted animate-pulse mx-auto" />
                    <div className="h-3 w-32 rounded bg-muted animate-pulse mx-auto" />
                </div>
            </div>
        </div>
    )
}
