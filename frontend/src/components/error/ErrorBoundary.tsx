'use client'

/**
 * React Error Boundary - Catches errors in React component tree
 *
 * Features:
 * - Catches unhandled React errors
 * - Logs errors to backend automatically
 * - Shows user-friendly error UI
 * - Provides error recovery options
 * - Supports custom fallback UI
 */

import { Component, ErrorInfo, ReactNode } from 'react'
import { logger } from '@/lib/logger'
import { captureException } from '@/lib/sentry'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { AlertCircle, Home, RefreshCw } from 'lucide-react'

interface Props {
    children?: ReactNode
    fallback?: ReactNode
    onError?: (error: Error, errorInfo: ErrorInfo) => void
    onReset?: () => void
    /** Pass an error directly (used by Next.js error.tsx convention) */
    error?: Error
    showDetails?: boolean
}

interface State {
    hasError: boolean
    error?: Error
    errorInfo?: ErrorInfo
}

export class ErrorBoundary extends Component<Props, State> {
    constructor(props: Props) {
        super(props)
        // If error is passed directly (Next.js error.tsx), render error UI immediately
        this.state = props.error
            ? { hasError: true, error: props.error }
            : { hasError: false }
    }

    static getDerivedStateFromError(error: Error): State {
        // Update state so next render shows fallback UI
        return { hasError: true, error }
    }

    componentDidCatch(error: Error, errorInfo: ErrorInfo) {
        // Log to backend via logger service
        logger.error(
            `React Error Boundary: ${error.message}`,
            {
                componentStack: errorInfo.componentStack,
                name: error.name,
                url: window.location.href,
            },
            error.stack
        )
        captureException(error, { componentStack: errorInfo.componentStack })

        // Store error info in state
        this.setState({ errorInfo })

        // Call custom error handler if provided
        this.props.onError?.(error, errorInfo)

        // Log to console in development
        if (process.env.NODE_ENV === 'development') {
            console.error('Error caught by boundary:', error, errorInfo)
        }
    }

    handleReset = () => {
        this.setState({ hasError: false, error: undefined, errorInfo: undefined })
        this.props.onReset?.()
    }

    handleGoHome = () => {
        window.location.href = '/'
    }

    handleReload = () => {
        window.location.reload()
    }

    render() {
        if (this.state.hasError) {
            // Use custom fallback if provided
            if (this.props.fallback) {
                return this.props.fallback
            }

            // Default error UI
            return (
                <div className="flex min-h-screen items-center justify-center p-4 bg-background">
                    <Card className="max-w-md w-full">
                        <CardHeader>
                            <div className="flex items-center gap-2 text-destructive">
                                <AlertCircle className="h-5 w-5" />
                                <CardTitle>Something went wrong</CardTitle>
                            </div>
                            <CardDescription>
                                An unexpected error occurred. We've been notified and will fix it soon.
                            </CardDescription>
                        </CardHeader>
                        <CardContent className="space-y-4">
                            {/* Show error details in development or if showDetails is true */}
                            {(process.env.NODE_ENV === 'development' || this.props.showDetails) && this.state.error && (
                                <div className="rounded-md bg-muted p-3 space-y-2">
                                    <div>
                                        <p className="text-sm font-medium text-destructive">
                                            {this.state.error.name}
                                        </p>
                                        <p className="text-xs text-muted-foreground mt-1">
                                            {this.state.error.message}
                                        </p>
                                    </div>
                                    {this.state.error.stack && (
                                        <details className="text-xs">
                                            <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
                                                Stack trace
                                            </summary>
                                            <pre className="mt-2 max-h-40 overflow-auto rounded bg-background p-2 text-[10px]">
                                                {this.state.error.stack}
                                            </pre>
                                        </details>
                                    )}
                                    {this.state.errorInfo?.componentStack && (
                                        <details className="text-xs">
                                            <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
                                                Component stack
                                            </summary>
                                            <pre className="mt-2 max-h-40 overflow-auto rounded bg-background p-2 text-[10px]">
                                                {this.state.errorInfo.componentStack}
                                            </pre>
                                        </details>
                                    )}
                                </div>
                            )}

                            {/* Action buttons */}
                            <div className="flex flex-col gap-2">
                                <Button
                                    onClick={this.handleReset}
                                    variant="default"
                                    className="w-full"
                                >
                                    <RefreshCw className="h-4 w-4 mr-2" />
                                    Try again
                                </Button>
                                <div className="flex gap-2">
                                    <Button
                                        onClick={this.handleReload}
                                        variant="outline"
                                        className="flex-1"
                                    >
                                        <RefreshCw className="h-4 w-4 mr-2" />
                                        Reload page
                                    </Button>
                                    <Button
                                        onClick={this.handleGoHome}
                                        variant="outline"
                                        className="flex-1"
                                    >
                                        <Home className="h-4 w-4 mr-2" />
                                        Go home
                                    </Button>
                                </div>
                            </div>

                            {/* Help text */}
                            <p className="text-xs text-muted-foreground text-center">
                                If this problem persists, please contact support with the error details above.
                            </p>
                        </CardContent>
                    </Card>
                </div>
            )
        }

        return this.props.children
    }
}
