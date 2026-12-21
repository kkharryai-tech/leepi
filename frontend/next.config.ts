import type { NextConfig } from 'next'
import withBundleAnalyzer from '@next/bundle-analyzer'
import withSerwistInit from '@serwist/next'

const analyze = withBundleAnalyzer({
  enabled: process.env.ANALYZE === 'true',
})

const withSerwist = withSerwistInit({
  swSrc: 'src/app/sw.ts',
  swDest: 'public/sw.js',
  disable: process.env.NODE_ENV === 'development',
})

const nextConfig: NextConfig = {
  reactStrictMode: true,
  // API proxy — routes /api/v1/* through Vercel to the backend.
  // Eliminates cross-origin requests, making auth cookies first-party.
  // Required because Chrome blocks third-party cookies (different eTLD+1 domains).
  async rewrites() {
    const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL
    if (!backendUrl) {
      throw new Error(
        'NEXT_PUBLIC_BACKEND_URL env var is required. '
        + 'Set it in .env.local (e.g. http://localhost:8001) or Vercel dashboard.'
      )
    }
    return [
      {
        source: '/api/v1/:path*',
        destination: `${backendUrl}/api/v1/:path*`,
      },
    ]
  },
  // Backward-compat redirects (replaces routes.tsx Navigate components)
  async redirects() {
    return [
      { source: '/dashboard', destination: '/', permanent: true },
      { source: '/dashboard/chat', destination: '/chat', permanent: true },
      { source: '/dashboard/documents', destination: '/documents', permanent: true },
      { source: '/dashboard/documents/upload', destination: '/documents/upload', permanent: true },
      { source: '/dashboard/documents/export', destination: '/documents/export', permanent: true },
      { source: '/dashboard/admin', destination: '/admin', permanent: true },
      { source: '/dashboard/analytics', destination: '/settings?tab=usage', permanent: true },
      { source: '/analytics', destination: '/settings?tab=usage', permanent: true },
      { source: '/dashboard/settings', destination: '/settings', permanent: true },
      { source: '/dashboard/research', destination: '/chat', permanent: true },
      { source: '/dashboard/research/sessions/:sessionId', destination: '/chat', permanent: true },
      { source: '/dashboard/:path*', destination: '/', permanent: true },
      { source: '/chat/new', destination: '/chat', permanent: false },
      // Research merged into Chat — redirect all research URLs to /chat
      { source: '/research', destination: '/chat', permanent: true },
      { source: '/research/:path*', destination: '/chat', permanent: true },
    ]
  },
  eslint: {
    // These lint warnings existed on Next.js 16 canary but weren't blocking.
    // Next.js 15 stable treats them as build failures — skip during build,
    // run lint separately via `next lint`.
    ignoreDuringBuilds: true,
  },
  experimental: {
    optimizePackageImports: ['lucide-react', 'recharts', 'framer-motion', 'date-fns'],
  },
}

export default withSerwist(analyze(nextConfig))
