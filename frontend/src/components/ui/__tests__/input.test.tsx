import { render, screen } from '@testing-library/react'
import { Input } from '../input'
import { describe, it, expect } from 'vitest'
import userEvent from '@testing-library/user-event'

describe('Input', () => {
    it('renders correctly', () => {
        render(<Input placeholder="Enter text" />)
        expect(screen.getByPlaceholderText('Enter text')).toBeInTheDocument()
    })

    it('handles user input', async () => {
        const user = userEvent.setup()
        render(<Input placeholder="Enter text" />)
        const input = screen.getByPlaceholderText('Enter text')

        await user.type(input, 'Hello')
        expect(input).toHaveValue('Hello')
    })

    it('can be disabled', () => {
        render(<Input disabled placeholder="Disabled" />)
        expect(screen.getByPlaceholderText('Disabled')).toBeDisabled()
    })

    it('applies custom classes', () => {
        render(<Input className="custom-class" placeholder="Custom" />)
        expect(screen.getByPlaceholderText('Custom')).toHaveClass('custom-class')
    })

    it('forwards refs', () => {
        const ref = React.createRef<HTMLInputElement>()
        render(<Input ref={ref} />)
        expect(ref.current).toBeInstanceOf(HTMLInputElement)
    })
})
import React from 'react'
