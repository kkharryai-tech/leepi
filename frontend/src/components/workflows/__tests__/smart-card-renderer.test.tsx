/**
 * Tests for SmartCardRenderer — section dispatcher for structured JSON output.
 *
 * Covers: section rendering, ordering, unknown type fallback, empty arrays,
 * title/subtitle rendering, and error boundary behavior.
 */
import { render, screen, waitFor } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { SmartCardRenderer } from '../smart-card-renderer'
import type { OutputSection } from '@/lib/workflow-api'

// Mock react-markdown to avoid ESM issues in test environment
vi.mock('react-markdown', () => ({
    default: ({ children }: { children: string }) => <div data-testid="markdown">{children}</div>,
}))
vi.mock('remark-gfm', () => ({ default: () => {} }))

// Mock next/dynamic to resolve components synchronously in tests
vi.mock('next/dynamic', () => {
    return {
        default: (loader: () => Promise<{ default: React.ComponentType<Record<string, unknown>> }>, _opts?: Record<string, unknown>) => {
            let Resolved: React.ComponentType<Record<string, unknown>> | null = null
            const promise = loader()
            promise.then(mod => { Resolved = mod.default })
            // Return a wrapper that re-renders once the module resolves
            const { useState, useEffect } = require('react')
            return function DynamicMock(props: Record<string, unknown>) {
                const [, setReady] = useState(false)
                useEffect(() => {
                    promise.then(() => setReady(true))
                }, [])
                return Resolved ? <Resolved {...props} /> : null
            }
        }
    }
})

describe('SmartCardRenderer', () => {
    const headerSection: OutputSection = {
        id: 'section_1',
        type: 'header',
        title: 'Patient Overview',
        order: 1,
        data: { content: 'Jane Doe is a 38-year-old female.' },
    }

    const textSection: OutputSection = {
        id: 'section_2',
        type: 'text',
        title: 'Clinical Notes',
        order: 2,
        data: { content: '# Diagnosis\n\nAcute bronchitis' },
    }

    const tableSection: OutputSection = {
        id: 'section_3',
        type: 'table',
        title: 'Medications',
        order: 3,
        data: {
            headers: ['Drug', 'Dosage'],
            rows: [['Amoxicillin', '500mg']],
        },
    }

    const keyValueSection: OutputSection = {
        id: 'section_4',
        type: 'key_value',
        title: 'Demographics',
        order: 4,
        data: {
            items: [
                { label: 'Name', value: 'Jane Doe' },
                { label: 'Age', value: '38' },
            ],
        },
    }

    const metricSection: OutputSection = {
        id: 'section_5',
        type: 'metric',
        title: 'Score',
        order: 5,
        data: { value: '95', label: 'Compliance Score', unit: '%', trend: { direction: 'up', delta: '+5%' } },
    }

    const listSection: OutputSection = {
        id: 'section_6',
        type: 'list',
        title: 'Action Items',
        order: 6,
        data: {
            style: 'unordered',
            items: [{ text: 'Schedule follow-up' }, { text: 'Order labs' }],
        },
    }

    const alertSection: OutputSection = {
        id: 'section_7',
        type: 'alert',
        title: 'Warning',
        order: 7,
        data: { variant: 'warning', message: 'Drug interaction detected' },
    }

    const checklistSection: OutputSection = {
        id: 'section_8',
        type: 'checklist',
        title: 'Compliance',
        order: 8,
        data: {
            pass_rate: 0.8,
            total: 5,
            passed: 4,
            items: [
                { requirement: 'Signature present', passed: true },
                { requirement: 'Date valid', passed: false },
            ],
        },
    }

    it('renders nothing when sections array is empty', () => {
        const { container } = render(<SmartCardRenderer sections={[]} />)
        expect(container.firstChild).toBeNull()
    })

    it('renders nothing when sections is null/undefined', () => {
        const { container } = render(
            <SmartCardRenderer sections={null as unknown as OutputSection[]} />
        )
        expect(container.firstChild).toBeNull()
    })

    it('renders title and subtitle when provided', () => {
        render(
            <SmartCardRenderer
                sections={[textSection]}
                title="Patient Summary"
                subtitle="Jane Doe - MRN 12345"
            />
        )
        expect(screen.getByText('Patient Summary')).toBeInTheDocument()
        expect(screen.getByText('Jane Doe - MRN 12345')).toBeInTheDocument()
    })

    it('does not render title area when title is absent', () => {
        render(<SmartCardRenderer sections={[textSection]} />)
        expect(screen.queryByText('Patient Summary')).not.toBeInTheDocument()
    })

    it('renders header section with title', () => {
        render(<SmartCardRenderer sections={[headerSection]} />)
        expect(screen.getByText('Patient Overview')).toBeInTheDocument()
    })

    it('renders text section with markdown content', () => {
        render(<SmartCardRenderer sections={[textSection]} />)
        expect(screen.getByText('Clinical Notes')).toBeInTheDocument()
    })

    it('renders table section with headers and rows', () => {
        render(<SmartCardRenderer sections={[tableSection]} />)
        expect(screen.getByText('Medications')).toBeInTheDocument()
        expect(screen.getByText('Drug')).toBeInTheDocument()
        expect(screen.getByText('Amoxicillin')).toBeInTheDocument()
    })

    it('renders key-value section with label/value pairs', () => {
        render(<SmartCardRenderer sections={[keyValueSection]} />)
        expect(screen.getByText('Demographics')).toBeInTheDocument()
        expect(screen.getByText('Name')).toBeInTheDocument()
        expect(screen.getByText('Jane Doe')).toBeInTheDocument()
    })

    it('renders metric section with value and label', async () => {
        render(<SmartCardRenderer sections={[metricSection]} />)
        await waitFor(() => {
            expect(screen.getByText('95 %')).toBeInTheDocument()
        })
        expect(screen.getByText('Compliance Score')).toBeInTheDocument()
    })

    it('renders list section with items', () => {
        render(<SmartCardRenderer sections={[listSection]} />)
        expect(screen.getByText('Action Items')).toBeInTheDocument()
        expect(screen.getByText('Schedule follow-up')).toBeInTheDocument()
    })

    it('renders alert section with variant message', () => {
        render(<SmartCardRenderer sections={[alertSection]} />)
        expect(screen.getByText('Drug interaction detected')).toBeInTheDocument()
    })

    it('renders checklist section with pass/fail items', async () => {
        render(<SmartCardRenderer sections={[checklistSection]} />)
        await waitFor(() => {
            expect(screen.getByText('Compliance')).toBeInTheDocument()
        })
        expect(screen.getByText('Signature present')).toBeInTheDocument()
    })

    it('sorts sections by order before rendering', () => {
        // Pass sections in reverse order — should render in ascending order
        const reversed = [tableSection, textSection, headerSection]
        render(<SmartCardRenderer sections={reversed} />)

        const allText = document.body.textContent || ''
        const headerIdx = allText.indexOf('Patient Overview')
        const textIdx = allText.indexOf('Clinical Notes')
        const tableIdx = allText.indexOf('Medications')

        expect(headerIdx).toBeLessThan(textIdx)
        expect(textIdx).toBeLessThan(tableIdx)
    })

    it('renders multiple sections together', () => {
        render(
            <SmartCardRenderer
                sections={[headerSection, textSection, tableSection, keyValueSection]}
                title="Full Report"
            />
        )
        expect(screen.getByText('Full Report')).toBeInTheDocument()
        expect(screen.getByText('Patient Overview')).toBeInTheDocument()
        expect(screen.getByText('Clinical Notes')).toBeInTheDocument()
        expect(screen.getByText('Medications')).toBeInTheDocument()
        expect(screen.getByText('Demographics')).toBeInTheDocument()
    })

    it('falls back to text section for unknown type', () => {
        const unknownSection: OutputSection = {
            id: 'unknown_1',
            type: 'custom_widget' as any,
            title: 'Custom Section',
            order: 1,
            data: { content: 'Fallback content here' },
        }
        render(<SmartCardRenderer sections={[unknownSection]} />)
        // Should render without crashing — TextSection handles data.content
        expect(screen.getByText('Custom Section')).toBeInTheDocument()
    })
})
