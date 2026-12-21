import { render, screen } from '@testing-library/react'
import { Card, CardHeader, CardTitle, CardDescription, CardContent, CardFooter } from '../card'
import { describe, it, expect } from 'vitest'

describe('Card', () => {
    it('renders correctly', () => {
        render(
            <Card>
                <CardHeader>
                    <CardTitle>Card Title</CardTitle>
                    <CardDescription>Card Description</CardDescription>
                </CardHeader>
                <CardContent>
                    <p>Card Content</p>
                </CardContent>
                <CardFooter>
                    <p>Card Footer</p>
                </CardFooter>
            </Card>
        )

        expect(screen.getByText('Card Title')).toBeInTheDocument()
        expect(screen.getByText('Card Description')).toBeInTheDocument()
        expect(screen.getByText('Card Content')).toBeInTheDocument()
        expect(screen.getByText('Card Footer')).toBeInTheDocument()
    })

    it('applies custom classes', () => {
        render(<Card className="custom-class">Content</Card>)
        // We look for the text content directly, the container might be the parent
        // But testing-library queries usually return the element containing the text.
        // However, Card renders a div. Let's find by text and check parent or check if it has class.
        // Actually, if we render text "Content", getByText returns the node containing "Content".
        // If Card renders {children} inside a div, getByText("Content") might return a text node or the div if it's direct text.
        // Let's use data-testid or just check if the container has the class if we render a simple div.
        // Better:
        const { container } = render(<Card className="custom-class">Content</Card>)
        expect(container.firstChild).toHaveClass('custom-class')
    })
})
