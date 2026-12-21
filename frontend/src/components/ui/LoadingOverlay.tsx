import { PowderExplosion } from './PowderExplosion'

interface LoadingOverlayProps {
    message?: string
}

export function LoadingOverlay({ message = 'Loading...' }: LoadingOverlayProps) {
    return (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-sm z-50 flex items-center justify-center">
            <div className="bg-card rounded-lg p-8 flex flex-col items-center gap-4 shadow-xl">
                <PowderExplosion size="lg" />
                <p className="text-sm font-medium text-foreground">
                    {message}
                </p>
            </div>
        </div>
    )
}
