import { QueryClient, QueryCache, MutationCache } from '@tanstack/react-query'

/**
 * Creates a QueryClient with sensible defaults for Leepi.
 *
 * - SSR: returns a fresh client per request (prevents cross-request cache leakage)
 * - Browser: returns a singleton (shared cache across the app)
 * - QueryCache.onError: catches non-HTTP errors not handled by api-client interceptor
 * - MutationCache.onError: catches unhandled mutation errors
 *
 * @returns The QueryClient instance
 */

let browserClient: QueryClient | undefined

function createQueryClient(): QueryClient {
  return new QueryClient({
    queryCache: new QueryCache({
      onError: (error: any, query) => {
        // Skip if component provides its own error handling via meta
        if (query.meta?.skipGlobalError) return
        // HTTP errors (401/403/429/5xx) already toasted by api-client interceptor
        // This layer only catches non-HTTP errors (JSON parse, network, etc.)
      },
    }),
    mutationCache: new MutationCache({
      onError: (error: any, _vars, _ctx, mutation) => {
        // Skip if the mutation provides its own onError handler
        if (mutation.options.onError) return
        // HTTP errors already toasted by api-client interceptor
      },
    }),
    defaultOptions: {
      queries: {
        staleTime: 60_000,
        gcTime: 5 * 60_000,
        retry: 2,
        refetchOnWindowFocus: false,
      },
    },
  })
}

export function getQueryClient(): QueryClient {
  if (typeof window === 'undefined') {
    return createQueryClient()
  }

  if (!browserClient) {
    browserClient = createQueryClient()
  }

  return browserClient
}
