import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, it, expect, vi } from 'vitest'
import { OAuthButton } from '../oauth-button'

describe('OAuthButton', () => {
    it('renders with default Google label', () => {
        render(<OAuthButton provider="google" onClick={() => {}} />)
        expect(screen.getByRole('button', { name: /continue with google/i })).toBeInTheDocument()
    })

    it('renders with default GitHub label', () => {
        render(<OAuthButton provider="github" onClick={() => {}} />)
        expect(screen.getByRole('button', { name: /continue with github/i })).toBeInTheDocument()
    })

    it('renders with custom label', () => {
        render(<OAuthButton provider="google" label="Sign up with Google" onClick={() => {}} />)
        expect(screen.getByRole('button', { name: /sign up with google/i })).toBeInTheDocument()
    })

    it('calls onClick when clicked', async () => {
        const user = userEvent.setup()
        const handleClick = vi.fn()
        render(<OAuthButton provider="google" onClick={handleClick} />)

        await user.click(screen.getByRole('button'))
        expect(handleClick).toHaveBeenCalledOnce()
    })

    it('is disabled when disabled prop is true', () => {
        render(<OAuthButton provider="google" onClick={() => {}} disabled />)
        expect(screen.getByRole('button')).toBeDisabled()
    })

    it('does not call onClick when disabled', async () => {
        const user = userEvent.setup()
        const handleClick = vi.fn()
        render(<OAuthButton provider="google" onClick={handleClick} disabled />)

        await user.click(screen.getByRole('button'))
        expect(handleClick).not.toHaveBeenCalled()
    })

    it('renders as type="button" to prevent form submission', () => {
        render(<OAuthButton provider="google" onClick={() => {}} />)
        expect(screen.getByRole('button')).toHaveAttribute('type', 'button')
    })
})
