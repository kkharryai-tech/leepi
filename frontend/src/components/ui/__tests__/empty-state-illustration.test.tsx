import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { EmptyStateIllustration } from '../empty-state-illustration'

describe('EmptyStateIllustration', () => {
    const variants = ['knowledge-base', 'workflows', 'chat', 'search', 'apps'] as const

    variants.forEach((variant) => {
        it(`renders ${variant} variant`, () => {
            render(<EmptyStateIllustration variant={variant} />)
            const el = screen.getByTestId(`empty-illustration-${variant}`)
            expect(el).toBeInTheDocument()
        })
    })

    it('sets aria-hidden on the SVG', () => {
        const { container } = render(<EmptyStateIllustration variant="chat" />)
        const svg = container.querySelector('svg')
        expect(svg).toHaveAttribute('aria-hidden', 'true')
    })

    it('applies custom className', () => {
        render(<EmptyStateIllustration variant="chat" className="custom-class" />)
        const el = screen.getByTestId('empty-illustration-chat')
        expect(el.className).toContain('custom-class')
    })
})
