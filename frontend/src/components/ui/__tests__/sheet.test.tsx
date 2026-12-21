import { render, screen } from '@testing-library/react'
import { Sheet, SheetTrigger, SheetContent, SheetHeader, SheetTitle, SheetDescription } from '../sheet'
import { describe, it, expect } from 'vitest'
import userEvent from '@testing-library/user-event'

// Mock ResizeObserver for Radix UI
global.ResizeObserver = class ResizeObserver {
    observe() { }
    unobserve() { }
    disconnect() { }
}

describe('Sheet', () => {
    it('renders correctly', async () => {
        const user = userEvent.setup()
        render(
            <Sheet>
                <SheetTrigger>Open Sheet</SheetTrigger>
                <SheetContent>
                    <SheetHeader>
                        <SheetTitle>Sheet Title</SheetTitle>
                        <SheetDescription>Sheet Description</SheetDescription>
                    </SheetHeader>
                    <p>Sheet Content</p>
                </SheetContent>
            </Sheet>
        )

        expect(screen.getByText('Open Sheet')).toBeInTheDocument()

        // Sheet content should not be visible initially
        expect(screen.queryByText('Sheet Title')).not.toBeInTheDocument()

        // Open sheet
        await user.click(screen.getByText('Open Sheet'))

        // Sheet content should be visible
        expect(screen.getByText('Sheet Title')).toBeInTheDocument()
        expect(screen.getByText('Sheet Description')).toBeInTheDocument()
        expect(screen.getByText('Sheet Content')).toBeInTheDocument()
    })
})
