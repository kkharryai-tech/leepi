/**
 * Reusable JSON-LD structured data component.
 * Server Component — renders a <script type="application/ld+json"> tag.
 * Sanitizes output to prevent XSS via </script> injection.
 */

interface JsonLdProps {
  data: Record<string, unknown> | Record<string, unknown>[]
}

export function JsonLd({ data }: JsonLdProps) {
  return (
    <script
      type="application/ld+json"
      dangerouslySetInnerHTML={{
        __html: JSON.stringify(data).replace(/</g, '\\u003c'),
      }}
    />
  )
}
