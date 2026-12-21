/**
 * Centralized query key factory for TanStack Query.
 *
 * Hierarchical keys enable granular cache invalidation:
 * - `queryKeys.documents.all` invalidates ALL document queries
 * - `queryKeys.documents.byFolder(id)` invalidates only that folder's list
 *
 * All keys use `as const` for type safety and structural sharing.
 */
export const queryKeys = {
  documents: {
    all: ['documents'] as const,
    byFolder: (folderId?: string | null) =>
      [...queryKeys.documents.all, { folderId }] as const,
    tree: () => [...queryKeys.documents.all, 'tree'] as const,
    shares: (folderId: string) =>
      [...queryKeys.documents.all, 'shares', folderId] as const,
    limits: () => [...queryKeys.documents.all, 'limits'] as const,
  },

  chat: {
    all: ['chat'] as const,
    sessions: () => [...queryKeys.chat.all, 'sessions'] as const,
    messages: (sessionId: string) =>
      [...queryKeys.chat.all, 'messages', sessionId] as const,
  },

  workflows: {
    all: ['workflows'] as const,
    templates: () => [...queryKeys.workflows.all, 'templates'] as const,
    custom: () => [...queryKeys.workflows.all, 'custom'] as const,
    execution: (id: string) =>
      [...queryKeys.workflows.all, 'execution', id] as const,
    executions: () => [...queryKeys.workflows.all, 'executions'] as const,
    quota: () => [...queryKeys.workflows.all, 'quota'] as const,
  },

  usage: {
    all: ['usage'] as const,
    quota: () => [...queryKeys.usage.all, 'quota'] as const,
    trend: (periodDays: number) => [...queryKeys.usage.all, 'trend', periodDays] as const,
    popularDocs: (limit: number) => [...queryKeys.usage.all, 'popularDocs', limit] as const,
  },

  intelligence: {
    all: ['intelligence'] as const,
    ragConfig: () => [...queryKeys.intelligence.all, 'ragConfig'] as const,
    prompts: () => [...queryKeys.intelligence.all, 'prompts'] as const,
    entities: (params?: Record<string, unknown>) =>
      [...queryKeys.intelligence.all, 'entities', params] as const,
    stats: () => [...queryKeys.intelligence.all, 'stats'] as const,
    classification: (docId: string) =>
      [...queryKeys.intelligence.all, 'classification', docId] as const,
  },

  connectors: {
    all: ['connectors'] as const,
    providers: () => [...queryKeys.connectors.all, 'providers'] as const,
    accounts: () => [...queryKeys.connectors.all, 'accounts'] as const,
    quota: () => [...queryKeys.connectors.all, 'quota'] as const,
    browse: (provider: string, query?: string) =>
      [...queryKeys.connectors.all, 'browse', provider, query] as const,
  },

  admin: {
    all: ['admin'] as const,
    users: (page?: number, search?: string) =>
      [...queryKeys.admin.all, 'users', page, search] as const,
    orgs: (page?: number) => [...queryKeys.admin.all, 'orgs', page] as const,
    teams: (orgId: string) => [...queryKeys.admin.all, 'teams', orgId] as const,
    ragasMetrics: (period: number) =>
      [...queryKeys.admin.all, 'ragasMetrics', period] as const,
    billing: (orgId: string) => [...queryKeys.admin.all, 'billing', orgId] as const,
    orgLimits: (orgId: string) =>
      [...queryKeys.admin.all, 'orgLimits', orgId] as const,
    superuserUsers: (page?: number, search?: string) =>
      [...queryKeys.admin.all, 'superuserUsers', page, search] as const,
    superuserOrgs: (page?: number, search?: string) =>
      [...queryKeys.admin.all, 'superuserOrgs', page, search] as const,
  },

  evaluation: {
    all: ['evaluation'] as const,
  },
} as const
