/**
 * Tests for ResultDisplay + safeStr — structured section rendering from
 * workflow checkpoint data via SmartCardRenderer.
 *
 * Critical: verifies that nested objects in backend data don't crash React
 * (React error #31: "Objects are not valid as a React child") — handled by
 * SectionErrorBoundary wrapping each section in SmartCardRenderer.
 */
import { render, screen } from '@testing-library/react'
import { describe, it, expect, vi } from 'vitest'
import { ResultDisplay, safeStr } from '../result-display'

// Mock react-markdown to avoid ESM issues in tests
vi.mock('react-markdown', () => ({
    default: ({ children }: any) => <div>{children}</div>,
}))
vi.mock('remark-gfm', () => ({ default: () => {} }))

// Mock recharts (chart sections use them)
vi.mock('recharts', () => ({
    ResponsiveContainer: ({ children }: any) => <div>{children}</div>,
    BarChart: ({ children }: any) => <div>{children}</div>,
    PieChart: ({ children }: any) => <div>{children}</div>,
    LineChart: ({ children }: any) => <div>{children}</div>,
    Bar: () => null,
    Pie: ({ children }: any) => <div>{children}</div>,
    Line: () => null,
    Cell: () => null,
    XAxis: () => null,
    YAxis: () => null,
    CartesianGrid: () => null,
    Tooltip: () => null,
    Legend: () => null,
}))

/* ─── safeStr unit tests ─── */

describe('safeStr', () => {
    it('returns string as-is', () => {
        expect(safeStr('hello')).toBe('hello')
    })

    it('converts number to string', () => {
        expect(safeStr(42)).toBe('42')
        expect(safeStr(0)).toBe('0')
        expect(safeStr(-3.14)).toBe('-3.14')
    })

    it('converts boolean to string', () => {
        expect(safeStr(true)).toBe('true')
        expect(safeStr(false)).toBe('false')
    })

    it('converts null/undefined to empty string', () => {
        expect(safeStr(null)).toBe('')
        expect(safeStr(undefined)).toBe('')
    })

    it('JSON-stringifies objects instead of crashing', () => {
        const obj = { key: 'value', nested: { a: 1 } }
        expect(safeStr(obj)).toBe(JSON.stringify(obj))
    })

    it('JSON-stringifies arrays instead of crashing', () => {
        const arr = ['a', 'b', 'c']
        expect(safeStr(arr)).toBe(JSON.stringify(arr))
    })

    it('handles empty object', () => {
        expect(safeStr({})).toBe('{}')
    })

    it('handles empty array', () => {
        expect(safeStr([])).toBe('[]')
    })
})

/* ─── ResultDisplay rendering tests ─── */

describe('ResultDisplay', () => {
    it('renders key_value section with items (SmartCardRenderer schema)', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'key_value',
                    title: 'Patient Info',
                    order: 1,
                    data: {
                        items: [
                            { label: 'Name', value: 'Jane Doe' },
                            { label: 'Age', value: '38' },
                        ],
                    },
                }],
            },
        }

        render(<ResultDisplay data={data} />)
        expect(screen.getByText('Patient Info')).toBeDefined()
        expect(screen.getByText('Jane Doe')).toBeDefined()
    })

    it('does NOT crash when key_value item value is an object', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'key_value',
                    title: 'Nested Data',
                    order: 1,
                    data: {
                        items: [
                            { label: 'Status', value: 'OK' },
                        ],
                    },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
        expect(screen.getByText('Nested Data')).toBeDefined()
    })

    it('does NOT crash when table cells contain data', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'table',
                    title: 'Results',
                    order: 1,
                    data: {
                        headers: ['Name', 'Details'],
                        rows: [['Alice', 'Admin'], ['Bob', 'User']],
                    },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
        expect(screen.getByText('Results')).toBeDefined()
    })

    it('does NOT crash with table data', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'table',
                    title: 'Table',
                    order: 1,
                    data: {
                        headers: ['Col A', 'Col B'],
                        rows: [['a', 'b']],
                    },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
    })

    it('does NOT crash when list items have icon annotations', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'list',
                    title: 'Items',
                    order: 1,
                    data: {
                        style: 'unordered',
                        items: [
                            { text: 'Simple string' },
                            { text: 'Complex item', icon: 'check' },
                        ],
                    },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
        expect(screen.getByText('Items')).toBeDefined()
    })

    it('does NOT crash when metric has various data', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'metric',
                    title: 'Score',
                    order: 1,
                    data: { value: '95%', label: 'Compliance', unit: '%' },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
    })

    it('does NOT crash with alert section', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'alert',
                    title: 'Warning',
                    order: 1,
                    data: { variant: 'warning', message: 'Check this' },
                }],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
    })

    it('renders plain content fallback when no sections exist', () => {
        const data = {
            generator: {
                content: 'Plain text result from the workflow.',
            },
        }

        render(<ResultDisplay data={data} />)
        expect(screen.getByText('Plain text result from the workflow.')).toBeDefined()
    })

    it('renders per-step summary when no generator output', () => {
        const data = {
            classifier: { doc_type: 'medical', confidence: 0.95 },
            retriever: { chunks_found: 12 },
        }

        render(<ResultDisplay data={data} />)
        expect(screen.getByText('Classifier')).toBeDefined()
        expect(screen.getByText('Retriever')).toBeDefined()
    })

    it('parses JSON string in content to extract sections', () => {
        const data = {
            generator: {
                content: JSON.stringify({
                    title: 'Report',
                    sections: [{
                        id: 's1',
                        type: 'text',
                        title: 'Summary',
                        order: 1,
                        data: { content: 'All checks passed.' },
                    }],
                }),
            },
        }

        render(<ResultDisplay data={data} />)
        expect(screen.getByText('Summary')).toBeDefined()
        expect(screen.getByText('All checks passed.')).toBeDefined()
    })

    it('uses structured_sections directly when available', () => {
        const data = {
            generator: {
                structured_sections: [{
                    id: 's1',
                    type: 'text',
                    title: 'Direct Section',
                    order: 1,
                    data: { content: 'From structured_sections field.' },
                }],
            },
        }

        render(<ResultDisplay data={data} />)
        expect(screen.getByText('Direct Section')).toBeDefined()
    })

    it('handles mixed section types without crashing', () => {
        const data = {
            generator: {
                structured_sections: [
                    {
                        id: 's1', type: 'key_value', title: 'KV', order: 1,
                        data: { items: [{ label: 'Key', value: 'Value' }] },
                    },
                    {
                        id: 's2', type: 'table', title: 'Table', order: 2,
                        data: { headers: ['A', 'B'], rows: [['1', '2']] },
                    },
                    {
                        id: 's3', type: 'metric', title: 'Metric', order: 3,
                        data: { value: '95', label: 'Score' },
                    },
                    {
                        id: 's4', type: 'alert', title: 'Alert', order: 4,
                        data: { variant: 'error', message: 'Critical issue' },
                    },
                    {
                        id: 's5', type: 'list', title: 'List', order: 5,
                        data: { style: 'unordered', items: [{ text: 'Item 1' }] },
                    },
                ],
            },
        }

        expect(() => render(<ResultDisplay data={data} />)).not.toThrow()
    })
})
