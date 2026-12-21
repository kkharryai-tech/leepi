import { MarketingNav } from '@/components/marketing/marketing-nav'
import { Footer } from '@/components/marketing/footer'

export default function MarketingLayout({
    children,
}: {
    children: React.ReactNode
}) {
    return (
        <div className="dark flex min-h-dvh flex-col bg-background" style={{ colorScheme: 'dark' }}>
            <MarketingNav />
            <main className="flex-1">{children}</main>
            <Footer />
        </div>
    )
}
