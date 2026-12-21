import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect } from 'vitest'
import { PasswordInput } from '../password-input'

describe('PasswordInput', () => {
    it('renders as password type by default', () => {
        render(<PasswordInput data-testid="pw" />)
        expect(screen.getByTestId('pw')).toHaveAttribute('type', 'password')
    })

    it('toggles to text type when eye icon is clicked', async () => {
        const user = userEvent.setup()
        render(<PasswordInput data-testid="pw" />)

        const toggle = screen.getByRole('button', { name: /show password/i })
        await user.click(toggle)

        expect(screen.getByTestId('pw')).toHaveAttribute('type', 'text')
    })

    it('toggles back to password type on second click', async () => {
        const user = userEvent.setup()
        render(<PasswordInput data-testid="pw" />)

        const toggle = screen.getByRole('button', { name: /show password/i })
        await user.click(toggle)
        expect(screen.getByTestId('pw')).toHaveAttribute('type', 'text')

        const hideToggle = screen.getByRole('button', { name: /hide password/i })
        await user.click(hideToggle)
        expect(screen.getByTestId('pw')).toHaveAttribute('type', 'password')
    })

    it('passes props through to the underlying input', () => {
        render(<PasswordInput id="test" placeholder="Enter password" disabled />)
        const input = screen.getByPlaceholderText('Enter password')
        expect(input).toHaveAttribute('id', 'test')
        expect(input).toBeDisabled()
    })

    it('toggle button has tabIndex -1 to avoid focus interference', () => {
        render(<PasswordInput />)
        const toggle = screen.getByRole('button', { name: /show password/i })
        expect(toggle).toHaveAttribute('tabindex', '-1')
    })
})
