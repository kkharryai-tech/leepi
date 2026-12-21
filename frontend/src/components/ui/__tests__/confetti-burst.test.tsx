import { render, screen, act } from '@testing-library/react'
import { ConfettiBurst, useConfetti } from '../confetti-burst'

describe('ConfettiBurst', () => {
    beforeEach(() => {
        vi.useFakeTimers()
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    it('renders confetti particles when active', () => {
        render(<ConfettiBurst active />)
        const container = screen.getByTestId('confetti-burst')
        expect(container).toBeInTheDocument()
        // Should have multiple particle elements
        expect(container.children.length).toBeGreaterThanOrEqual(20)
    })

    it('does not render when inactive', () => {
        render(<ConfettiBurst active={false} />)
        expect(screen.queryByTestId('confetti-burst')).not.toBeInTheDocument()
    })

    it('auto-cleans after 2 seconds', () => {
        const onDone = vi.fn()
        render(<ConfettiBurst active onDone={onDone} />)
        expect(screen.getByTestId('confetti-burst')).toBeInTheDocument()

        act(() => {
            vi.advanceTimersByTime(2500)
        })

        expect(onDone).toHaveBeenCalledTimes(1)
    })
})

describe('useConfetti', () => {
    function TestComponent() {
        const { fire, ConfettiComponent } = useConfetti()
        return (
            <div>
                <button onClick={fire} data-testid="fire-btn">Fire</button>
                <ConfettiComponent />
            </div>
        )
    }

    beforeEach(() => {
        vi.useFakeTimers()
    })

    afterEach(() => {
        vi.useRealTimers()
    })

    it('shows confetti when fire() is called', async () => {
        render(<TestComponent />)
        expect(screen.queryByTestId('confetti-burst')).not.toBeInTheDocument()

        await act(async () => {
            screen.getByTestId('fire-btn').click()
        })

        expect(screen.getByTestId('confetti-burst')).toBeInTheDocument()
    })

    it('hides confetti after timeout', async () => {
        render(<TestComponent />)

        await act(async () => {
            screen.getByTestId('fire-btn').click()
        })

        expect(screen.getByTestId('confetti-burst')).toBeInTheDocument()

        act(() => {
            vi.advanceTimersByTime(2500)
        })

        expect(screen.queryByTestId('confetti-burst')).not.toBeInTheDocument()
    })
})
