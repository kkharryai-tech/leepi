import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import { ConnectorLogo, GoogleDriveLogo, NotionLogo, SlackLogo } from '../connector-logos'

describe('ConnectorLogo', () => {
    it('renders Google Drive logo for google_drive provider', () => {
        render(<ConnectorLogo provider="google_drive" />)
        expect(screen.getByTestId('connector-logo-google_drive')).toBeInTheDocument()
    })

    it('renders Notion logo for notion provider', () => {
        render(<ConnectorLogo provider="notion" />)
        expect(screen.getByTestId('connector-logo-notion')).toBeInTheDocument()
    })

    it('renders Slack logo for slack provider', () => {
        render(<ConnectorLogo provider="slack" />)
        expect(screen.getByTestId('connector-logo-slack')).toBeInTheDocument()
    })

    it('renders fallback icon for unknown provider', () => {
        render(<ConnectorLogo provider="dropbox" />)
        expect(screen.getByTestId('connector-logo-fallback')).toBeInTheDocument()
    })

    it('applies custom size', () => {
        render(<ConnectorLogo provider="google_drive" size={24} />)
        const svg = screen.getByTestId('connector-logo-google_drive').querySelector('svg')
        expect(svg).toHaveAttribute('width', '24')
        expect(svg).toHaveAttribute('height', '24')
    })
})

describe('Individual logos', () => {
    it('renders GoogleDriveLogo as SVG', () => {
        const { container } = render(<GoogleDriveLogo />)
        expect(container.querySelector('svg')).toBeInTheDocument()
    })

    it('renders NotionLogo as SVG', () => {
        const { container } = render(<NotionLogo />)
        expect(container.querySelector('svg')).toBeInTheDocument()
    })

    it('renders SlackLogo as SVG', () => {
        const { container } = render(<SlackLogo />)
        expect(container.querySelector('svg')).toBeInTheDocument()
    })
})
