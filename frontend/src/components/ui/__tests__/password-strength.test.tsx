import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { PasswordStrength } from '../password-strength'

describe('PasswordStrength', () => {
    it('renders nothing when password is empty', () => {
        const { container } = render(<PasswordStrength password="" />)
        expect(container.firstChild).toBeNull()
    })

    it('shows "Weak" for a short lowercase-only password', () => {
        render(<PasswordStrength password="abc" />)
        expect(screen.getByText('Weak')).toBeInTheDocument()
    })

    it('shows "Fair" for a password meeting 2 requirements', () => {
        render(<PasswordStrength password="abcdefgh" />)
        expect(screen.getByText('Fair')).toBeInTheDocument()
    })

    it('shows "Good" for a password meeting 3 requirements', () => {
        render(<PasswordStrength password="Abcdefgh" />)
        expect(screen.getByText('Good')).toBeInTheDocument()
    })

    it('shows "Strong" for a password meeting 4 requirements', () => {
        render(<PasswordStrength password="Abcdefg1" />)
        expect(screen.getByText('Strong')).toBeInTheDocument()
    })

    it('shows "Very strong" for a password meeting all 5 requirements', () => {
        render(<PasswordStrength password="Abcdefg1!" />)
        expect(screen.getByText('Very strong')).toBeInTheDocument()
    })

    it('renders all 5 requirement labels', () => {
        render(<PasswordStrength password="test" />)
        expect(screen.getByText('At least 8 characters')).toBeInTheDocument()
        expect(screen.getByText('One lowercase letter')).toBeInTheDocument()
        expect(screen.getByText('One uppercase letter')).toBeInTheDocument()
        expect(screen.getByText('One digit')).toBeInTheDocument()
        expect(screen.getByText('One special character (@$!%*?&)')).toBeInTheDocument()
    })

    it('renders 4 strength bars', () => {
        const { container } = render(<PasswordStrength password="test" />)
        // 4 bars inside the flex container
        const bars = container.querySelectorAll('.rounded-full')
        expect(bars.length).toBe(4)
    })
})
