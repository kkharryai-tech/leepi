import { render, screen } from '@testing-library/react'
import { Button } from '../button'
import { describe, it, expect } from 'vitest'
import userEvent from '@testing-library/user-event'

describe('Button', () => {
    it('renders correctly', () => {
        render(<Button>Click me</Button>)
        expect(screen.getByRole('button', { name: /click me/i })).toBeInTheDocument()
    })

    it('applies variant classes', () => {
        render(<Button variant="destructive">Delete</Button>)
        const button = screen.getByRole('button', { name: /delete/i })
        expect(button).toHaveClass('bg-destructive')
    })

    it('applies size classes', () => {
        render(<Button size="sm">Small</Button>)
        const button = screen.getByRole('button', { name: /small/i })
        expect(button).toHaveClass('h-9')
    })

    it('handles click events', async () => {
        const handleClick = vi.fn()
        const user = userEvent.setup()
        render(<Button onClick={handleClick}>Click me</Button>)

        await user.click(screen.getByRole('button', { name: /click me/i }))
        expect(handleClick).toHaveBeenCalledTimes(1)
    })

    it('can be disabled', () => {
        render(<Button disabled>Disabled</Button>)
        expect(screen.getByRole('button', { name: /disabled/i })).toBeDisabled()
    })
})
