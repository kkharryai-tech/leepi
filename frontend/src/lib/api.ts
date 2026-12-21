import { ApiClient } from './api-client'

// All REST API calls go through the same-origin /api/v1 path.
// Next.js rewrites proxy these to the backend (see next.config.ts).
// This eliminates cross-origin issues and makes auth cookies first-party.
const baseURL = '/api/v1'

// Instantiate the robust client
const apiClient = new ApiClient({
  baseURL,
  withCredentials: true, // Send httpOnly auth cookies
})

// Export the axios instance to maintain backward compatibility
// All existing imports of `import api from '@/lib/api'` will now get 
// the axios instance managed by our new Class.
const api = apiClient.axiosInstance

export { apiClient }
export default api
