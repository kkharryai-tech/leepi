/**
 * Frontend logger service for Leepi.ai.
 * 
 * Provides structured logging that:
 * - Logs to console in development
 * - Sends logs to backend for persistence
 * - Captures global JS errors and unhandled rejections
 */

import api from './api';

type LogLevel = 'debug' | 'info' | 'warn' | 'error';

interface LogMetadata {
    [key: string]: unknown;
}

interface ClientLogPayload {
    level: string;
    message: string;
    log_type?: string;
    stack?: string;
    url?: string;
    userAgent?: string;
    metadata?: LogMetadata;
}

class Logger {
    private initialized = false;

    /**
     * Send log to backend (fire and forget).
     */
    private async send(level: LogLevel, message: string, metadata?: LogMetadata, logType?: string, stack?: string): Promise<void> {
        // Always log to console
        const consoleFn = level === 'error' ? console.error :
            level === 'warn' ? console.warn :
                level === 'debug' ? console.debug : console.log;
        consoleFn(`[${level.toUpperCase()}]`, message, metadata || '');

        // Send to backend
        try {
            const payload: ClientLogPayload = {
                level,
                message,
                log_type: logType,
                stack,
                url: typeof window !== 'undefined' ? window.location.href : undefined,
                userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : undefined,
                metadata,
            };
            await api.post('/logs/client', payload);
        } catch {
            // Silently fail - don't create infinite loop if logging endpoint fails
        }
    }

    /**
     * Log debug message.
     */
    debug(message: string, metadata?: LogMetadata): void {
        this.send('debug', message, metadata);
    }

    /**
     * Log info message.
     */
    info(message: string, metadata?: LogMetadata): void {
        this.send('info', message, metadata);
    }

    /**
     * Log warning message.
     */
    warn(message: string, metadata?: LogMetadata): void {
        this.send('warn', message, metadata);
    }

    /**
     * Log error message.
     */
    error(message: string, metadata?: LogMetadata, stack?: string): void {
        this.send('error', message, metadata, undefined, stack);
    }

    /**
     * Capture and report an Error object.
     */
    captureError(error: Error, metadata?: LogMetadata): void {
        this.send('error', error.message, {
            ...metadata,
            name: error.name,
        }, 'js_error', error.stack);
    }

    /**
     * Capture API error from axios.
     */
    captureApiError(error: unknown, metadata?: LogMetadata): void {
        const axiosError = error as {
            message?: string;
            response?: { status?: number; data?: unknown };
            config?: { url?: string; method?: string };
        };

        this.send('error', axiosError.message || 'API Error', {
            ...metadata,
            status: axiosError.response?.status,
            url: axiosError.config?.url,
            method: axiosError.config?.method,
        }, 'api_error');
    }

    /**
     * Log performance metric.
     */
    performance(metric: string, durationMs: number, metadata?: LogMetadata): void {
        this.send('info', `Performance: ${metric}`, {
            ...metadata,
            duration_ms: durationMs,
            metric,
        }, 'performance');
    }

    /**
     * Log API call timing.
     */
    apiCall(method: string, url: string, durationMs: number, status?: number, error?: boolean): void {
        const level: LogLevel = error ? 'error' : 'info';
        this.send(level, `API ${method} ${url}`, {
            method,
            url,
            duration_ms: durationMs,
            status,
            error,
        }, 'api_timing');
    }

    /**
     * Track user action for analytics.
     */
    userAction(action: string, metadata?: LogMetadata): void {
        this.send('info', `User action: ${action}`, metadata, 'user_action');
    }

    /**
     * Measure function execution time (synchronous).
     */
    measure<T>(name: string, fn: () => T): T {
        const start = performance.now();
        try {
            const result = fn();
            const duration = performance.now() - start;
            this.performance(name, duration);
            return result;
        } catch (error) {
            const duration = performance.now() - start;
            this.performance(name, duration, { error: true });
            throw error;
        }
    }

    /**
     * Measure async function execution time.
     */
    async measureAsync<T>(name: string, fn: () => Promise<T>): Promise<T> {
        const start = performance.now();
        try {
            const result = await fn();
            const duration = performance.now() - start;
            this.performance(name, duration);
            return result;
        } catch (error) {
            const duration = performance.now() - start;
            this.performance(name, duration, { error: true });
            throw error;
        }
    }

    /**
     * Initialize global error handlers.
     * Call this once at app startup.
     */
    init(): void {
        if (this.initialized || typeof window === 'undefined') return;
        this.initialized = true;

        // Global error handler
        window.onerror = (message, source, lineno, colno, error) => {
            this.send('error', String(message), {
                source,
                lineno,
                colno,
            }, 'js_error', error?.stack);
            return false; // Don't suppress the error
        };

        // Unhandled promise rejection handler
        window.onunhandledrejection = (event) => {
            const reason = event.reason;
            const message = reason?.message || 'Unhandled promise rejection';
            this.send('error', message, {
                name: reason?.name,
            }, 'promise_rejection', reason?.stack);
        };

        console.log('[Logger] Initialized global error handlers');
    }
}

// Export singleton instance
export const logger = new Logger();
