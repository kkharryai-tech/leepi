/**
 * System Logs Dashboard component for admin panel.
 * 
 * Shows logs with charts and filters. Only accessible to superusers.
 */

import { useEffect, useState, useCallback } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { RefreshCw, AlertCircle, Info, AlertTriangle, Database, Globe, Server } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, PieChart, Pie, Cell } from 'recharts'
import api from '@/lib/api'

interface LogRecord {
    id: string
    source: string
    level: string
    logType: string | null
    message: string
    stackTrace: string | null
    metadata: Record<string, unknown>
    loggedAt: string
}

interface LogSummary {
    periodHours: number
    totalCount: number
    bySource: Record<string, number>
    byLevel: Record<string, number>
    byType: Record<string, number>
    errorRatePerHour: number
}

interface LogListResponse {
    logs: LogRecord[]
    total: number
    page: number
    pageSize: number
}

const LEVEL_COLORS: Record<string, string> = {
    debug: '#6B7280',
    info: '#3B82F6',
    warning: '#F59E0B',
    warn: '#F59E0B',
    error: '#EF4444',
    critical: '#DC2626',
}

const SOURCE_COLORS: Record<string, string> = {
    backend: '#8B5CF6',
    database: '#10B981',
    frontend: '#F59E0B',
}

const SOURCE_ICONS: Record<string, React.ReactNode> = {
    backend: <Server className="h-4 w-4" />,
    database: <Database className="h-4 w-4" />,
    frontend: <Globe className="h-4 w-4" />,
}

const LEVEL_ICONS: Record<string, React.ReactNode> = {
    error: <AlertCircle className="h-4 w-4 text-red-500" />,
    critical: <AlertCircle className="h-4 w-4 text-red-700" />,
    warning: <AlertTriangle className="h-4 w-4 text-yellow-500" />,
    warn: <AlertTriangle className="h-4 w-4 text-yellow-500" />,
    info: <Info className="h-4 w-4 text-primary" />,
    debug: <Info className="h-4 w-4 text-muted-foreground" />,
}

export function SystemLogs() {
    const [loading, setLoading] = useState(false)
    const [summary, setSummary] = useState<LogSummary | null>(null)
    const [logs, setLogs] = useState<LogRecord[]>([])
    const [totalLogs, setTotalLogs] = useState(0)

    // Filters
    const [source, setSource] = useState<string>('all')
    const [level, setLevel] = useState<string>('all')
    const [periodHours, setPeriodHours] = useState<number>(24)
    const [page, setPage] = useState(1)
    const [expandedLog, setExpandedLog] = useState<string | null>(null)

    const fetchSummary = useCallback(async () => {
        try {
            const { data } = await api.get<LogSummary>('/logs/summary', {
                params: { period_hours: periodHours }
            })
            setSummary(data)
        } catch (error) {
            console.error('Failed to fetch log summary:', error)
        }
    }, [periodHours])

    const fetchLogs = useCallback(async () => {
        try {
            setLoading(true)
            const params: Record<string, string | number> = {
                period_hours: periodHours,
                page,
                page_size: 25,
            }
            if (source !== 'all') params.source = source
            if (level !== 'all') params.level = level

            const { data } = await api.get<LogListResponse>('/logs/', { params })
            setLogs(data.logs)
            setTotalLogs(data.total)
        } catch (error) {
            console.error('Failed to fetch logs:', error)
        } finally {
            setLoading(false)
        }
    }, [periodHours, source, level, page])

    useEffect(() => {
        fetchSummary()
        fetchLogs()
    }, [fetchSummary, fetchLogs])

    const refresh = () => {
        fetchSummary()
        fetchLogs()
    }

    // Chart data
    const sourceChartData = summary ? Object.entries(summary.bySource).map(([name, value]) => ({
        name,
        value,
        fill: SOURCE_COLORS[name] || '#6B7280',
    })) : []

    const levelChartData = summary ? Object.entries(summary.byLevel).map(([name, value]) => ({
        name,
        value,
        fill: LEVEL_COLORS[name] || '#6B7280',
    })) : []

    const formatDate = (dateStr: string) => {
        const date = new Date(dateStr)
        return date.toLocaleString()
    }

    return (
        <div className="space-y-4">
            {/* Header with filters */}
            <div className="flex items-center justify-between">
                <div>
                    <h3 className="text-lg font-medium">System Logs</h3>
                    <p className="text-sm text-muted-foreground mt-1">
                        View application logs from all system components. Use filters to narrow down by source (backend, database, frontend) and severity level. Click any log row to see full details and stack traces.
                    </p>
                </div>
                <div className="flex items-center gap-2">
                    <Select value={periodHours.toString()} onValueChange={(v) => setPeriodHours(Number(v))}>
                        <SelectTrigger className="w-[120px]">
                            <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                            <SelectItem value="1">Last hour</SelectItem>
                            <SelectItem value="6">Last 6h</SelectItem>
                            <SelectItem value="24">Last 24h</SelectItem>
                            <SelectItem value="168">Last week</SelectItem>
                        </SelectContent>
                    </Select>
                    <Select value={source} onValueChange={setSource}>
                        <SelectTrigger className="w-[130px]">
                            <SelectValue placeholder="Source" />
                        </SelectTrigger>
                        <SelectContent>
                            <SelectItem value="all">All Sources</SelectItem>
                            <SelectItem value="backend">Backend</SelectItem>
                            <SelectItem value="database">Database</SelectItem>
                            <SelectItem value="frontend">Frontend</SelectItem>
                        </SelectContent>
                    </Select>
                    <Select value={level} onValueChange={setLevel}>
                        <SelectTrigger className="w-[120px]">
                            <SelectValue placeholder="Level" />
                        </SelectTrigger>
                        <SelectContent>
                            <SelectItem value="all">All Levels</SelectItem>
                            <SelectItem value="error">Error</SelectItem>
                            <SelectItem value="warning">Warning</SelectItem>
                            <SelectItem value="info">Info</SelectItem>
                            <SelectItem value="debug">Debug</SelectItem>
                        </SelectContent>
                    </Select>
                    <Button variant="outline" size="icon" onClick={refresh} disabled={loading}>
                        <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
                    </Button>
                </div>
            </div>

            {/* Summary cards */}
            <div className="grid gap-4 md:grid-cols-4">
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Total Logs</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold">{summary?.totalCount ?? 0}</div>
                        <p className="text-xs text-muted-foreground">in last {periodHours}h</p>
                    </CardContent>
                </Card>
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Errors</CardTitle>
                        <AlertCircle className="h-4 w-4 text-red-500" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold text-red-500">
                            {(summary?.byLevel?.error ?? 0) + (summary?.byLevel?.critical ?? 0)}
                        </div>
                        <p className="text-xs text-muted-foreground">
                            {summary?.errorRatePerHour?.toFixed(1) ?? 0}/hour
                        </p>
                    </CardContent>
                </Card>
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Warnings</CardTitle>
                        <AlertTriangle className="h-4 w-4 text-yellow-500" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold text-yellow-500">
                            {(summary?.byLevel?.warning ?? 0) + (summary?.byLevel?.warn ?? 0)}
                        </div>
                    </CardContent>
                </Card>
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">By Type</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="flex flex-wrap gap-1">
                            {summary?.byType && Object.entries(summary.byType).slice(0, 3).map(([type, count]) => (
                                <Badge key={type} variant="secondary" className="text-xs">
                                    {type}: {count}
                                </Badge>
                            ))}
                        </div>
                    </CardContent>
                </Card>
            </div>

            {/* Charts */}
            <div className="grid gap-4 md:grid-cols-2">
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">By Source</CardTitle>
                        <CardDescription>Distribution of logs by source</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <ResponsiveContainer width="100%" height={200}>
                            <PieChart>
                                <Pie
                                    data={sourceChartData}
                                    dataKey="value"
                                    nameKey="name"
                                    cx="50%"
                                    cy="50%"
                                    outerRadius={80}
                                    label={({ name, value }) => `${name}: ${value}`}
                                >
                                    {sourceChartData.map((entry, index) => (
                                        <Cell key={`cell-${index}`} fill={entry.fill} />
                                    ))}
                                </Pie>
                                <Tooltip />
                            </PieChart>
                        </ResponsiveContainer>
                    </CardContent>
                </Card>
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">By Level</CardTitle>
                        <CardDescription>Distribution of logs by severity</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <ResponsiveContainer width="100%" height={200}>
                            <BarChart data={levelChartData}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="name" />
                                <YAxis />
                                <Tooltip />
                                <Bar dataKey="value">
                                    {levelChartData.map((entry, index) => (
                                        <Cell key={`cell-${index}`} fill={entry.fill} />
                                    ))}
                                </Bar>
                            </BarChart>
                        </ResponsiveContainer>
                    </CardContent>
                </Card>
            </div>

            {/* Log table */}
            <Card>
                <CardHeader>
                    <CardTitle className="text-sm">Recent Logs</CardTitle>
                    <CardDescription>Showing {logs.length} of {totalLogs} logs</CardDescription>
                </CardHeader>
                <CardContent>
                    <Table>
                        <TableHeader>
                            <TableRow>
                                <TableHead className="w-[140px]">Time</TableHead>
                                <TableHead className="w-[100px]">Source</TableHead>
                                <TableHead className="w-[80px]">Level</TableHead>
                                <TableHead>Message</TableHead>
                            </TableRow>
                        </TableHeader>
                        <TableBody>
                            {logs.map((log) => (
                                <>
                                    <TableRow
                                        key={log.id}
                                        className="cursor-pointer hover:bg-muted/50"
                                        onClick={() => setExpandedLog(expandedLog === log.id ? null : log.id)}
                                    >
                                        <TableCell className="text-xs text-muted-foreground">
                                            {formatDate(log.loggedAt)}
                                        </TableCell>
                                        <TableCell>
                                            <div className="flex items-center gap-1">
                                                {SOURCE_ICONS[log.source]}
                                                <span className="text-xs">{log.source}</span>
                                            </div>
                                        </TableCell>
                                        <TableCell>
                                            <div className="flex items-center gap-1">
                                                {LEVEL_ICONS[log.level]}
                                                <Badge
                                                    variant="outline"
                                                    className="text-xs"
                                                    style={{ borderColor: LEVEL_COLORS[log.level] }}
                                                >
                                                    {log.level}
                                                </Badge>
                                            </div>
                                        </TableCell>
                                        <TableCell className="max-w-[400px] truncate text-sm">
                                            {log.message}
                                        </TableCell>
                                    </TableRow>
                                    {expandedLog === log.id && (
                                        <TableRow key={`${log.id}-details`}>
                                            <TableCell colSpan={4} className="bg-muted/30">
                                                <div className="space-y-2 p-2 text-sm">
                                                    <div><strong>Type:</strong> {log.logType || 'N/A'}</div>
                                                    <div><strong>Message:</strong> {log.message}</div>
                                                    {log.stackTrace && (
                                                        <div>
                                                            <strong>Stack:</strong>
                                                            <pre className="mt-1 max-h-40 overflow-auto rounded bg-muted p-2 text-xs">
                                                                {log.stackTrace}
                                                            </pre>
                                                        </div>
                                                    )}
                                                    {Object.keys(log.metadata).length > 0 && (
                                                        <div>
                                                            <strong>Metadata:</strong>
                                                            <pre className="mt-1 max-h-20 overflow-auto rounded bg-muted p-2 text-xs">
                                                                {JSON.stringify(log.metadata, null, 2)}
                                                            </pre>
                                                        </div>
                                                    )}
                                                </div>
                                            </TableCell>
                                        </TableRow>
                                    )}
                                </>
                            ))}
                            {logs.length === 0 && (
                                <TableRow>
                                    <TableCell colSpan={4} className="text-center text-muted-foreground">
                                        No logs found
                                    </TableCell>
                                </TableRow>
                            )}
                        </TableBody>
                    </Table>
                    {/* Pagination */}
                    {totalLogs > 25 && (
                        <div className="flex items-center justify-center gap-2 pt-4">
                            <Button
                                variant="outline"
                                size="sm"
                                disabled={page <= 1}
                                onClick={() => setPage(p => p - 1)}
                            >
                                Previous
                            </Button>
                            <span className="text-sm text-muted-foreground">
                                Page {page} of {Math.ceil(totalLogs / 25)}
                            </span>
                            <Button
                                variant="outline"
                                size="sm"
                                disabled={page >= Math.ceil(totalLogs / 25)}
                                onClick={() => setPage(p => p + 1)}
                            >
                                Next
                            </Button>
                        </div>
                    )}
                </CardContent>
            </Card>
        </div>
    )
}
