import axios, { AxiosInstance, AxiosRequestConfig, AxiosResponse, InternalAxiosRequestConfig } from 'axios'
import { toast } from 'sonner'
import { useAuth } from '@/stores/auth-store'
import { transformResponseKeys, transformRequestKeys } from './api-transformer'

// Configuration interface for the API Client
interface ApiClientConfig {
    baseURL: string
    headers?: Record<string, string>
    timeout?: number
    withCredentials?: boolean
    trailingSlashEndpoints?: string[] // List of endpoints that REQUIRE trailing slashes
}

// Default config
const DEFAULT_CONFIG: ApiClientConfig = {
    baseURL: '/api/v1',
    headers: {
        'Content-Type': 'application/json',
    },
    timeout: 30000,
    trailingSlashEndpoints: [
        '/documents', // Standard endpoints that need slash
    ],
}

/**
 * Robust API Client interacting with the Backend.
 * Encapsulates:
 * 1. snake_case <-> camelCase transformation
 * 2. Auth token injection
 * 3. Logging & Performance tracking
 * 4. Trailing slash normalisation for FastAPI
 */
export class ApiClient {
    private client: AxiosInstance
    private config: ApiClientConfig
    private _isRefreshing = false
    private _refreshSubscribers: Array<(success: boolean) => void> = []
    private _refreshTimer: ReturnType<typeof setTimeout> | null = null
    private _silentRefreshRetries = 0
    private static readonly MAX_SILENT_REFRESH_RETRIES = 3
    private static readonly SILENT_REFRESH_RETRY_MS = 30000

    constructor(config: Partial<ApiClientConfig> = {}) {
        this.config = { ...DEFAULT_CONFIG, ...config }

        this.client = axios.create({
            baseURL: this.config.baseURL,
            headers: this.config.headers,
            timeout: this.config.timeout,
            withCredentials: this.config.withCredentials,
        })

        this.registerInterceptors()
    }

    /**
     * Register all request/response interceptors
     */
    private registerInterceptors() {
        this.client.interceptors.request.use(this.handleRequest.bind(this))
        this.client.interceptors.request.use(this.handleTrailingSlash.bind(this))
        this.client.interceptors.request.use(this.handleAuth.bind(this))

        this.client.interceptors.response.use(
            this.handleResponse.bind(this),
            this.handleError.bind(this)
        )
    }

    /**
     * 1. Transform Request Keys (camel -> snake)
     */
    private handleRequest(config: InternalAxiosRequestConfig): InternalAxiosRequestConfig {
        if (
            config.data &&
            typeof config.data === 'object' &&
            !(config.data instanceof FormData)
        ) {
            config.data = transformRequestKeys(config.data)
        }
        return config
    }

    /**
     * 2. Handle Trailing Slashes for specific endpoints
     */
    private handleTrailingSlash(config: InternalAxiosRequestConfig): InternalAxiosRequestConfig {
        if (config.url) {
            const urlWithoutQuery = config.url.split('?')[0]
            const needsSlash = this.config.trailingSlashEndpoints || []

            for (const path of needsSlash) {
                if (urlWithoutQuery === path && !urlWithoutQuery.endsWith('/')) {
                    // Reconstruct logic: replace the base path with path + /
                    // Careful to only replace the EXACT match
                    if (config.url === path) {
                        config.url = `${path}/`
                    } else if (config.url.startsWith(`${path}?`)) {
                        config.url = config.url.replace(`${path}?`, `${path}/?`)
                    }
                    break
                }
            }
        }
        return config
    }

    /**
     * 3. Inject Context Headers & Metadata
     *
     * Auth token is delivered via httpOnly cookie (withCredentials: true),
     * so no Authorization header injection needed. Custom context headers
     * (X-User-Id, X-Org-Id) are still sent for backend request tracing.
     */
    private handleAuth(config: InternalAxiosRequestConfig): InternalAxiosRequestConfig {
        const { user } = useAuth.getState()

        if (user && config.headers) {
            config.headers['X-User-Id'] = user.id
            config.headers['X-Org-Id'] = user.orgId
        }

        // Add timing metadata for performance logging
        ; (config as any).metadata = { startTime: Date.now() }

        return config
    }

    /**
     * 4. Handle Response (Transform keys, Log success)
     */
    private handleResponse(response: AxiosResponse): AxiosResponse {
        // Transform keys snake -> camel (skip binary responses like Blob/ArrayBuffer)
        if (
            response.data &&
            typeof response.data === 'object' &&
            !(response.data instanceof Blob) &&
            !(response.data instanceof ArrayBuffer)
        ) {
            response.data = transformResponseKeys(response.data)
        }

        this.logRequest(response.config as any, response.status, false)
        return response
    }

    /**
     * Schedule a proactive token refresh at 75% of the token's lifetime.
     * Prevents 401 errors by refreshing before the access token expires.
     */
    public scheduleProactiveRefresh(expiresInSeconds: number) {
        if (this._refreshTimer) clearTimeout(this._refreshTimer)
        // Refresh at 75% of lifetime, minimum 60s
        const refreshAtMs = Math.max(expiresInSeconds * 0.75, 60) * 1000
        this._refreshTimer = setTimeout(() => this.silentRefresh(), refreshAtMs)
    }

    /**
     * Silently refresh the access token using the httpOnly refresh_token cookie.
     * On success, schedules the next proactive refresh and resets retry counter.
     * On failure, schedules a retry (up to 3 times) and logs a warning.
     * Coordinates with the reactive 401 handler via _isRefreshing semaphore.
     */
    public async silentRefresh(): Promise<boolean> {
        // A2: If already refreshing, queue as subscriber instead of starting duplicate
        if (this._isRefreshing) {
            return new Promise<boolean>((resolve) => {
                this._refreshSubscribers.push(resolve)
            })
        }

        this._isRefreshing = true
        try {
            const res = await this.client.post('/auth/refresh', undefined, {
                _skipErrorInterceptor: true,
            } as any)
            const expiresIn = res.data?.expiresIn
            if (expiresIn) this.scheduleProactiveRefresh(expiresIn)
            // A3: Reset retry counter on success
            this._silentRefreshRetries = 0
            // A2: Notify all queued subscribers
            this._refreshSubscribers.forEach(cb => cb(true))
            this._refreshSubscribers = []
            return true
        } catch (err: any) {
            // A4: Log warning with status and message
            console.warn('[ApiClient] silentRefresh failed:', {
                status: err?.response?.status,
                message: err?.message,
            })
            // A2: Notify subscribers of failure
            this._refreshSubscribers.forEach(cb => cb(false))
            this._refreshSubscribers = []
            // A3: Schedule retry if under max retries
            this._silentRefreshRetries++
            if (this._silentRefreshRetries < ApiClient.MAX_SILENT_REFRESH_RETRIES) {
                this._refreshTimer = setTimeout(
                    () => this.silentRefresh(),
                    ApiClient.SILENT_REFRESH_RETRY_MS
                )
            }
            return false
        } finally {
            this._isRefreshing = false
        }
    }

    /**
     * Attempt token refresh with one retry after a 1-second delay.
     * Returns true if any attempt succeeds.
     */
    private async attemptRefreshWithRetry(): Promise<boolean> {
        try {
            const res = await this.client.post('/auth/refresh', undefined, {
                _skipErrorInterceptor: true,
            } as any)
            const expiresIn = res.data?.expiresIn
            if (expiresIn) this.scheduleProactiveRefresh(expiresIn)
            return true
        } catch (err1: any) {
            // First attempt failed — retry once after 1s
            await new Promise(resolve => setTimeout(resolve, 1000))
            try {
                const res = await this.client.post('/auth/refresh', undefined, {
                    _skipErrorInterceptor: true,
                } as any)
                const expiresIn = res.data?.expiresIn
                if (expiresIn) this.scheduleProactiveRefresh(expiresIn)
                return true
            } catch (err2: any) {
                // A4: Log warning after both attempts fail
                console.warn('[ApiClient] reactive refresh failed:', {
                    attempt1: { status: err1?.response?.status, message: err1?.message },
                    attempt2: { status: err2?.response?.status, message: err2?.message },
                })
                return false
            }
        }
    }

    /**
     * 5. Handle Errors — categorized by status with auto token refresh.
     *
     * - Network errors: toast + reject
     * - 401: attempt token refresh via httpOnly cookie, retry original request
     * - 403/429/5xx: user-facing toasts with Sonner dedup keys
     * - 400/404/422: silently rejected (components handle inline)
     */
    private async handleError(error: any): Promise<any> {
        const status = error.response?.status
        this.logRequest(error.config as any, status, true, error)

        // Network error — no response object at all
        if (!error.response) {
            toast.error('Connection error', {
                description: 'Please check your internet connection.',
                id: 'network-error',
            })
            return Promise.reject(error)
        }

        // Skip interceptor flag (used during refresh to prevent loops)
        if (error.config?._skipErrorInterceptor) {
            return Promise.reject(error)
        }

        switch (status) {
            case 401: {
                const { isAuthenticated } = useAuth.getState()
                if (!isAuthenticated) break

                if (!this._isRefreshing) {
                    this._isRefreshing = true
                    const success = await this.attemptRefreshWithRetry()
                    this._isRefreshing = false
                    this._refreshSubscribers.forEach(cb => cb(success))
                    this._refreshSubscribers = []

                    if (success) {
                        return this.client.request(error.config)
                    } else {
                        try {
                            await this.client.post('/auth/logout', undefined, {
                                _skipErrorInterceptor: true,
                            } as any)
                        } catch { /* best effort */ }
                        useAuth.getState().logout()
                    }
                } else {
                    return new Promise((resolve, reject) => {
                        this._refreshSubscribers.push((success) => {
                            if (success) resolve(this.client.request(error.config))
                            else reject(error)
                        })
                    })
                }
                break
            }
            case 403:
                toast.error('Access denied', {
                    description: "You don't have permission for this action.",
                    id: 'forbidden-error',
                })
                break
            case 429: {
                const retryAfter = error.response.headers?.['retry-after']
                const seconds = retryAfter ? parseInt(retryAfter, 10) : 30
                toast.warning('Too many requests', {
                    description: `Please wait ${seconds}s and try again.`,
                    id: 'rate-limit',
                })
                break
            }
            case 500: case 502: case 503: case 504:
                toast.error('Server error', {
                    description: 'Something went wrong. Please try again.',
                    id: 'server-error',
                })
                break
        }

        return Promise.reject(error)
    }

    /**
     * Async Logger helper
     */
    private logRequest(config: any, status: number | undefined, isError: boolean, errorObj?: any) {
        if (!config) return

        // Skip logging the log endpoint itself
        if (config.url && config.url.includes('/logs/client')) return

        const duration = config.metadata?.startTime
            ? Date.now() - config.metadata.startTime
            : 0

        // Dynamic import to avoid circular dependency
        import('./logger').then(({ logger }) => {
            logger.apiCall(
                config.method?.toUpperCase() || 'GET',
                config.url || '',
                duration,
                status,
                isError
            )

            if (isError && errorObj) {
                logger.captureApiError(errorObj, { duration_ms: duration })
            } else if (duration > 2000) {
                logger.warn(`Slow API call: ${config.method} ${config.url}`, {
                    duration_ms: duration,
                    threshold_ms: 2000,
                    status,
                })
            }
        }).catch(() => { })
    }

    // Public Axios instance accessor if needed
    public get axiosInstance(): AxiosInstance {
        return this.client
    }
}
