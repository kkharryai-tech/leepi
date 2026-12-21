import type { Metadata } from 'next'
import { FEATURES } from '@/data/features'
import { FeatureDetailLayout } from '@/components/marketing/feature-detail-layout'

const feature = FEATURES.find(f => f.slug === 'connectors')!

export const metadata: Metadata = {
    title: 'Connectors - Import from Google Drive, Notion, and Slack',
    description:
        'OAuth-based connectors for Google Drive, Notion, and Slack. AES-GCM encrypted token storage with automatic refresh. Browse, select, and import with one click.',
    alternates: { canonical: '/features/connectors' },
}

const FAQS = [
    {
        question: 'Which apps can I connect?',
        answer:
            'Leepi.ai currently supports Google Drive, Notion, and Slack via OAuth. Google Drive lets you browse folders, select files, and import them with one click. Notion lets you import pages and databases as searchable documents. Slack lets you capture channel messages and threads as knowledge sources. Each connector uses OAuth-based authentication so you never share your password with Leepi.ai.',
    },
    {
        question: 'How are credentials stored?',
        answer:
            'Leepi.ai uses a self-hosted Nango OAuth engine that handles the entire token lifecycle. After you approve access via the provider\'s consent screen, tokens are stored with AES-GCM encryption in a dedicated database. Nango automatically refreshes expired tokens via a background job, so you never need to re-authenticate. The backend communicates with providers through Nango\'s proxy API, which decrypts tokens on the fly for each request.',
    },
    {
        question: 'Are connectors available on all plans?',
        answer:
            'Connectors are available on paid plans. Starter includes 1 connected account and 50 imports per month. Pro includes 3 connected accounts and 500 imports per month. Business has unlimited accounts and imports. The Free tier does not include connectors. A "connected account" means one authorized connection to a service, for example one Google Drive account.',
    },
]

export default function ConnectorsPage() {
    return <FeatureDetailLayout feature={feature} faqs={FAQS} />
}
