import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { SettingsSidebar } from '../settings-sidebar'

describe('SettingsSidebar', () => {
    const defaultProps = {
        activeTab: 'profile',
        onTabChange: vi.fn(),
        isOrgAdmin: false,
        isSuperuser: false,
    }

    it('renders Account section for all users', () => {
        render(<SettingsSidebar {...defaultProps} />)
        expect(screen.getByText('Account')).toBeInTheDocument()
        expect(screen.getByText('Profile')).toBeInTheDocument()
        expect(screen.getByText('Appearance')).toBeInTheDocument()
        expect(screen.getByText('Usage')).toBeInTheDocument()
    })

    it('hides Workspace section when isOrgAdmin=false', () => {
        render(<SettingsSidebar {...defaultProps} isOrgAdmin={false} />)
        expect(screen.queryByText('Workspace')).not.toBeInTheDocument()
    })

    it('shows Workspace section when isOrgAdmin=true', () => {
        render(<SettingsSidebar {...defaultProps} isOrgAdmin={true} />)
        expect(screen.getByText('Workspace')).toBeInTheDocument()
        expect(screen.getByText('General')).toBeInTheDocument()
        expect(screen.getByText('Members')).toBeInTheDocument()
    })

    it('hides System section when isSuperuser=false', () => {
        render(<SettingsSidebar {...defaultProps} isSuperuser={false} />)
        expect(screen.queryByText('System')).not.toBeInTheDocument()
    })

    it('shows System section when isSuperuser=true', () => {
        render(<SettingsSidebar {...defaultProps} isSuperuser={true} />)
        expect(screen.getByText('System')).toBeInTheDocument()
        expect(screen.getByText('Overview')).toBeInTheDocument()
        expect(screen.getByText('Users')).toBeInTheDocument()
        expect(screen.getByText('Organizations')).toBeInTheDocument()
        expect(screen.getByText('Logs')).toBeInTheDocument()
        expect(screen.getByText('Evaluation')).toBeInTheDocument()
    })

    it('highlights the active tab', () => {
        render(<SettingsSidebar {...defaultProps} activeTab="profile" />)
        const profileButton = screen.getByText('Profile').closest('button')!
        expect(profileButton.className).toContain('text-primary')
    })

    it('calls onTabChange when item clicked', async () => {
        const onTabChange = vi.fn()
        const user = userEvent.setup()
        render(<SettingsSidebar {...defaultProps} onTabChange={onTabChange} />)

        await user.click(screen.getByText('Appearance'))
        expect(onTabChange).toHaveBeenCalledWith('appearance')
    })
})
