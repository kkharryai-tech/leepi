/**
 * System Overview Dashboard for admin panel.
 *
 * Shows comprehensive system metrics including tokens, costs, APIs, performance, and reliability.
 */

import { useEffect, useState, useCallback } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import {
    RefreshCw, DollarSign, Zap, Activity, Database,
    TrendingUp, TrendingDown, Clock, CheckCircle2, XCircle, AlertTriangle
} from 'lucide-react'
import { LineChart, Line, BarChart, Bar, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts'
import api from '@/lib/api'

interface SystemMetrics {
    tokens: {
        total: number
        today: number
        thisMonth: number
        byFeature: Array<{ name: string; value: number }>
        trend: Array<{ date: string; tokens: number }>
    }
    costs: {
        total: number
        byModel: Array<{ name: string; value: number; cost: number }>
        byFeature: Array<{ name: string; value: number }>
        trend: Array<{ date: string; cost: number }>
    }
    apis: {
        totalCalls: number
        successRate: number
        byEndpoint: Array<{ endpoint: string; count: number; avgLatency: number }>
    }
    performance: {
        avgLatency: number
        p50: number
        p90: number
        p99: number
        slowestEndpoints: Array<{ endpoint: string; avgLatency: number; count: number }>
        trend: Array<{ date: string; latency: number }>
    }
    reliability: {
        uptime: number
        errorRate: number
        errorsToday: number
        errorsThisMonth: number
        recentErrors: Array<{ timestamp: string; endpoint: string; error: string; status: number | null }>
    }
    resources: {
        activeUsers: number
        totalDocuments: number
        totalOrganizations: number
        storageUsed: number
        storageLimit: number
        databaseSize: number
    }
}

export function SystemOverview() {
    const [loading, setLoading] = useState(false)
    const [metrics, setMetrics] = useState<SystemMetrics | null>(null)
    const [periodDays, setPeriodDays] = useState<number>(7)
    const [lastRefresh, setLastRefresh] = useState<Date>(new Date())

    const fetchMetrics = useCallback(async () => {
        try {
            setLoading(true)
            const { data } = await api.get<SystemMetrics>('/admin/metrics/overview', {
                params: { period: periodDays }
            })
            setMetrics(data)
            setLastRefresh(new Date())
        } catch (error) {
            console.error('Failed to fetch system metrics:', error)
        } finally {
            setLoading(false)
        }
    }, [periodDays])

    useEffect(() => {
        fetchMetrics()
        // Auto-refresh every 60 seconds
        const interval = setInterval(fetchMetrics, 60000)
        return () => clearInterval(interval)
    }, [fetchMetrics])

    const formatNumber = (num: number) => {
        if (num >= 1000000) return `${(num / 1000000).toFixed(1)}M`
        if (num >= 1000) return `${(num / 1000).toFixed(1)}K`
        return num.toFixed(0)
    }

    const bytesToGB = (bytes: number) => {
        return (bytes / (1024 * 1024 * 1024)).toFixed(2)
    }

    const formatCurrency = (amount: number) => {
        return new Intl.NumberFormat('en-US', {
            style: 'currency',
            currency: 'USD',
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        }).format(amount)
    }

    if (!metrics) {
        return (
            <div className="flex items-center justify-center h-40">
                <div className="text-muted-foreground">Loading system metrics...</div>
            </div>
        )
    }

    const storagePercent = (metrics.resources.storageUsed / metrics.resources.storageLimit) * 100

    return (
        <div className="space-y-6">
            {/* Header */}
            <div className="flex items-center justify-between">
                <div>
                    <h3 className="text-2xl font-bold">System Overview</h3>
                    <p className="text-sm text-muted-foreground">
                        Monitor your platform&apos;s health at a glance. Track token usage, costs, API performance, and system reliability. Use the period selector to view trends over different time ranges.
                    </p>
                    <p className="text-xs text-muted-foreground mt-1">
                        Last updated: {lastRefresh.toLocaleTimeString()}
                    </p>
                </div>
                <div className="flex items-center gap-2">
                    <select
                        value={periodDays}
                        onChange={(e) => setPeriodDays(Number(e.target.value))}
                        className="border rounded px-3 py-2 text-sm"
                    >
                        <option value="1">Last 24h</option>
                        <option value="7">Last 7 days</option>
                        <option value="30">Last 30 days</option>
                        <option value="90">Last 90 days</option>
                    </select>
                    <Button variant="outline" size="icon" onClick={fetchMetrics} disabled={loading}>
                        <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
                    </Button>
                </div>
            </div>

            {/* Key Metrics Cards */}
            <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
                {/* Tokens */}
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Total Tokens</CardTitle>
                        <Zap className="h-4 w-4 text-orange-500" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold">{formatNumber(metrics.tokens.total)}</div>
                        <div className="flex items-center gap-2 text-xs text-muted-foreground">
                            <span>Today: {formatNumber(metrics.tokens.today)}</span>
                            <span>•</span>
                            <span>Month: {formatNumber(metrics.tokens.thisMonth)}</span>
                        </div>
                    </CardContent>
                </Card>

                {/* Costs */}
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Total Cost</CardTitle>
                        <DollarSign className="h-4 w-4 text-green-500" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold">{formatCurrency(metrics.costs.total)}</div>
                        <p className="text-xs text-muted-foreground">
                            Total cost across all models and features
                        </p>
                    </CardContent>
                </Card>

                {/* API Calls */}
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">API Calls</CardTitle>
                        <Activity className="h-4 w-4 text-primary" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold">{formatNumber(metrics.apis.totalCalls)}</div>
                        <div className="flex items-center gap-2 text-xs">
                            <Badge variant={metrics.apis.successRate >= 99 ? "default" : "destructive"} className="text-xs">
                                {metrics.apis.successRate.toFixed(2)}% success
                            </Badge>
                        </div>
                    </CardContent>
                </Card>

                {/* Performance */}
                <Card>
                    <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="text-sm font-medium">Avg Latency</CardTitle>
                        <Clock className="h-4 w-4 text-purple-500" />
                    </CardHeader>
                    <CardContent>
                        <div className="text-2xl font-bold">{metrics.performance.avgLatency}ms</div>
                        <div className="flex items-center gap-2 text-xs text-muted-foreground">
                            <span>P50: {metrics.performance.p50}ms</span>
                            <span>•</span>
                            <span>P99: {metrics.performance.p99}ms</span>
                        </div>
                    </CardContent>
                </Card>
            </div>

            {/* Reliability & Resources */}
            <div className="grid gap-4 md:grid-cols-2">
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">System Reliability</CardTitle>
                        <CardDescription>Uptime and error tracking</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                                {metrics.reliability.uptime >= 99.9 ? (
                                    <CheckCircle2 className="h-5 w-5 text-green-500" />
                                ) : metrics.reliability.uptime >= 99 ? (
                                    <AlertTriangle className="h-5 w-5 text-yellow-500" />
                                ) : (
                                    <XCircle className="h-5 w-5 text-red-500" />
                                )}
                                <span className="text-sm font-medium">Uptime</span>
                            </div>
                            <span className="text-2xl font-bold">{metrics.reliability.uptime.toFixed(2)}%</span>
                        </div>
                        <div className="space-y-2">
                            <div className="flex justify-between text-sm">
                                <span className="text-muted-foreground">Error Rate</span>
                                <span className="font-medium">{metrics.reliability.errorRate.toFixed(3)}%</span>
                            </div>
                            <div className="flex justify-between text-sm">
                                <span className="text-muted-foreground">Errors Today</span>
                                <span className="font-medium text-red-500">{metrics.reliability.errorsToday}</span>
                            </div>
                            <div className="flex justify-between text-sm">
                                <span className="text-muted-foreground">Errors This Month</span>
                                <span className="font-medium">{metrics.reliability.errorsThisMonth}</span>
                            </div>
                        </div>
                    </CardContent>
                </Card>

                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Resource Usage</CardTitle>
                        <CardDescription>Current system resources</CardDescription>
                    </CardHeader>
                    <CardContent className="space-y-4">
                        <div className="grid grid-cols-2 gap-4 text-sm">
                            <div>
                                <div className="text-muted-foreground">Active Users</div>
                                <div className="text-2xl font-bold">{metrics.resources.activeUsers}</div>
                            </div>
                            <div>
                                <div className="text-muted-foreground">Organizations</div>
                                <div className="text-2xl font-bold">{metrics.resources.totalOrganizations}</div>
                            </div>
                            <div>
                                <div className="text-muted-foreground">Documents</div>
                                <div className="text-2xl font-bold">{formatNumber(metrics.resources.totalDocuments)}</div>
                            </div>
                            <div>
                                <div className="text-muted-foreground">DB Size</div>
                                <div className="text-2xl font-bold">{bytesToGB(metrics.resources.databaseSize)}GB</div>
                            </div>
                        </div>
                        <div className="space-y-2">
                            <div className="flex justify-between text-sm">
                                <span className="text-muted-foreground">Storage Used</span>
                                <span className="font-medium">
                                    {bytesToGB(metrics.resources.storageUsed)}GB / {bytesToGB(metrics.resources.storageLimit)}GB
                                </span>
                            </div>
                            <Progress value={storagePercent} className="h-2" />
                        </div>
                    </CardContent>
                </Card>
            </div>

            {/* Charts Row 1: Tokens & Costs */}
            <div className="grid gap-4 md:grid-cols-2">
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Token Usage Trend</CardTitle>
                        <CardDescription>Daily token consumption</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <ResponsiveContainer width="100%" height={250}>
                            <AreaChart data={metrics.tokens.trend}>
                                <defs>
                                    <linearGradient id="colorTokens" x1="0" y1="0" x2="0" y2="1">
                                        <stop offset="5%" stopColor="#F59E0B" stopOpacity={0.8} />
                                        <stop offset="95%" stopColor="#F59E0B" stopOpacity={0} />
                                    </linearGradient>
                                </defs>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="date" />
                                <YAxis />
                                <Tooltip />
                                <Area type="monotone" dataKey="count" stroke="#F59E0B" fillOpacity={1} fill="url(#colorTokens)" />
                            </AreaChart>
                        </ResponsiveContainer>
                    </CardContent>
                </Card>

                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Cost Trend</CardTitle>
                        <CardDescription>Daily cost breakdown</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <ResponsiveContainer width="100%" height={250}>
                            <AreaChart data={metrics.costs.trend}>
                                <defs>
                                    <linearGradient id="colorCost" x1="0" y1="0" x2="0" y2="1">
                                        <stop offset="5%" stopColor="#10B981" stopOpacity={0.8} />
                                        <stop offset="95%" stopColor="#10B981" stopOpacity={0} />
                                    </linearGradient>
                                </defs>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="date" />
                                <YAxis />
                                <Tooltip formatter={(value: number | undefined) => formatCurrency(value || 0)} />
                                <Area type="monotone" dataKey="cost" stroke="#10B981" fillOpacity={1} fill="url(#colorCost)" />
                            </AreaChart>
                        </ResponsiveContainer>
                    </CardContent>
                </Card>
            </div>

            {/* Charts Row 2: Performance */}
            <div className="grid gap-4">
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Latency Percentiles</CardTitle>
                        <CardDescription>Response time distribution</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <ResponsiveContainer width="100%" height={250}>
                            <LineChart data={metrics.performance.trend}>
                                <CartesianGrid strokeDasharray="3 3" />
                                <XAxis dataKey="date" />
                                <YAxis />
                                <Tooltip />
                                <Legend />
                                <Line type="monotone" dataKey="p50" stroke="#3B82F6" name="P50" strokeWidth={2} />
                                <Line type="monotone" dataKey="p90" stroke="#F59E0B" name="P90" strokeWidth={2} />
                                <Line type="monotone" dataKey="p99" stroke="#EF4444" name="P99" strokeWidth={2} />
                            </LineChart>
                        </ResponsiveContainer>
                    </CardContent>
                </Card>
            </div>

            {/* Breakdown Tables */}
            <div className="grid gap-4 md:grid-cols-3">
                {/* Tokens by Feature */}
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Tokens by Feature</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="space-y-2">
                            {metrics.tokens.byFeature
                                .sort((a, b) => b.value - a.value)
                                .map((item) => (
                                    <div key={item.name} className="flex justify-between items-center text-sm">
                                        <span className="text-muted-foreground capitalize">{item.name}</span>
                                        <span className="font-medium">{formatNumber(item.value)}</span>
                                    </div>
                                ))}
                        </div>
                    </CardContent>
                </Card>

                {/* Costs by Model */}
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Costs by Model</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="space-y-2">
                            {metrics.costs.byModel
                                .sort((a, b) => b.cost - a.cost)
                                .map((item) => (
                                    <div key={item.name} className="flex justify-between items-center text-sm">
                                        <span className="text-muted-foreground">{item.name}</span>
                                        <span className="font-medium">{formatCurrency(item.cost)}</span>
                                    </div>
                                ))}
                        </div>
                    </CardContent>
                </Card>

                {/* Top Endpoints */}
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Top API Endpoints</CardTitle>
                    </CardHeader>
                    <CardContent>
                        <div className="space-y-2">
                            {metrics.apis.byEndpoint
                                .sort((a, b) => b.count - a.count)
                                .slice(0, 5)
                                .map((item) => (
                                    <div key={item.endpoint} className="flex justify-between items-center text-sm">
                                        <span className="text-muted-foreground truncate">{item.endpoint}</span>
                                        <span className="font-medium">{formatNumber(item.count)}</span>
                                    </div>
                                ))}
                        </div>
                    </CardContent>
                </Card>
            </div>

            {/* Recent Errors */}
            {metrics.reliability.recentErrors.length > 0 && (
                <Card>
                    <CardHeader>
                        <CardTitle className="text-sm">Recent Errors</CardTitle>
                        <CardDescription>Latest system errors requiring attention</CardDescription>
                    </CardHeader>
                    <CardContent>
                        <div className="space-y-2">
                            {metrics.reliability.recentErrors.map((error, idx) => (
                                <div key={idx} className="flex items-start gap-2 p-2 border rounded text-sm">
                                    <AlertTriangle className="h-4 w-4 text-red-500 mt-0.5" />
                                    <div className="flex-1">
                                        <div className="flex items-center gap-2">
                                            <Badge variant="destructive" className="text-xs">{error.endpoint}</Badge>
                                            {error.status && <Badge variant="outline" className="text-xs">{error.status}</Badge>}
                                            <span className="text-xs text-muted-foreground">
                                                {new Date(error.timestamp).toLocaleString()}
                                            </span>
                                        </div>
                                        <p className="text-xs mt-1">{error.error}</p>
                                    </div>
                                </div>
                            ))}
                        </div>
                    </CardContent>
                </Card>
            )}
        </div>
    )
}