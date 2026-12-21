import Link from 'next/link'
import { LeepiLogo } from '@/components/ui/leepi-logo'

export default function NotFound() {
    return (
        <div className="min-h-screen bg-background flex items-center justify-center">
            <div className="text-center space-y-6">
                <LeepiLogo size="lg" className="mx-auto" />
                <div className="space-y-2">
                    <h1 className="text-4xl font-bold text-foreground">404</h1>
                    <p className="text-muted-foreground max-w-sm mx-auto">
                        The page you're looking for doesn't exist or has been moved.
                    </p>
                </div>
                <Link
                    href="/"
                    className="inline-flex items-center gap-2 px-4 py-2 min-h-[48px] rounded-xl bg-primary text-primary-foreground hover:bg-primary/90 transition-all"
                >
                    Go Home
                </Link>
            </div>
        </div>
    )
}
