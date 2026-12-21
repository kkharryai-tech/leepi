import type { MetadataRoute } from 'next'

export default function robots(): MetadataRoute.Robots {
    return {
        rules: [
            {
                userAgent: '*',
                allow: ['/', '/features', '/use-cases', '/tools', '/login', '/register', '/share'],
                disallow: ['/chat', '/documents', '/studio', '/settings', '/admin', '/api/'],
            },
            {
                userAgent: 'GPTBot',
                allow: ['/', '/features', '/use-cases', '/tools', '/share'],
                disallow: ['/chat', '/documents', '/studio', '/settings', '/admin', '/api/'],
            },
            {
                userAgent: 'PerplexityBot',
                allow: ['/', '/features', '/use-cases', '/tools', '/share'],
                disallow: ['/chat', '/documents', '/studio', '/settings', '/admin', '/api/'],
            },
            {
                userAgent: 'CCBot',
                disallow: ['/'],
            },
        ],
        sitemap: 'https://leepi.ai/sitemap.xml',
    }
}
