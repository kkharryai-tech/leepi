# Leepi.ai — Frontend Documentation

> **Last Updated:** April 3, 2026 (Remove Google OAuth + connectors UI — not functional)
> **Audience:** New developer onboarding
> **Frontend URL:** [https://leepi.ai](https://leepi.ai)
> **Backend API:** Proxied via Next.js rewrites — frontend calls `/api/v1/*` (same-origin), Next.js forwards to `https://api.example.com/api/v1/*`
> **Source:** `frontend/` directory in monorepo

---

## Table of Contents

1. [Tech Stack](#tech-stack)
2. [Quick Start](#quick-start)
3. [Project Structure](#project-structure)
4. [Routing & Pages](#routing--pages)
5. [API Proxy Architecture](#api-proxy-architecture)
6. [API Layer (FE-BE Wiring)](#api-layer-fe-be-wiring)
7. [Authentication](#authentication)
8. [WebSocket Chat Streaming](#websocket-chat-streaming)
9. [State Management (Zustand)](#state-management-zustand)
10. [Component Library](#component-library)
11. [Design System & Theme](#design-system--theme)
12. [Key Patterns & Quirks](#key-patterns--quirks)
13. [Testing](#testing)
14. [Build & Deployment](#build--deployment)
15. [Environment Variables](#environment-variables)
16. [Docker (Local)](#docker-local)
17. [Railway (Production Backend)](#railway-production-backend)
18. [Vercel (Production Frontend)](#vercel-production-frontend)
19. [Troubleshooting](#troubleshooting)
20. [Mobile & PWA](#mobile--pwa)

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Framework | Next.js | App Router, SSR, file-based routing |
| UI | React | Component rendering |
| Language | TypeScript | Type safety |
| Styling | Tailwind CSS | Utility-first CSS (`@config` directive required) |
| State (client) | Zustand | Client-only state (UI selections, toggles, view modes) |
| State (server) | TanStack Query | Server state (API data, caching, dedup, background refetch) |
| HTTP | Axios | REST API calls |
| Forms | React Hook Form + Zod | Form handling + validation |
| UI Primitives | Radix UI | Headless accessible components |
| Icons | Lucide React | Icon library |
| Charts | Recharts | Data visualization |
| Animations | Framer Motion | Spring physics, transitions (reduced: removed from button/card/PageShell, CSS transitions in PageShell) |
| Bundle Analysis | @next/bundle-analyzer | Webpack bundle visualization (`ANALYZE=true npm run build`) |
| Toasts | Sonner | Toast notifications |
| Markdown | react-markdown + remark-gfm | Render LLM responses |
| Dates | date-fns | Date formatting |
| Drag & Drop | react-dropzone | File uploads |
| Drag & Drop (DnD Kit) | @dnd-kit/core, @dnd-kit/sortable, @dnd-kit/utilities | Document drag-and-drop to folders (installed, wiring pending) |
| Tests | Vitest + Testing Library | Unit tests |
| OAuth SDK | @nangohq/frontend | Nango OAuth popup for connected apps |
| E2E Tests | Playwright | Browser tests |
| PWA | @serwist/next + serwist | Service worker, offline caching, installability |
| Page Transitions | Framer Motion (AnimatePresence) | Slide+fade between routes via PageTransition wrapper |

---

## Quick Start

```bash
# Install dependencies
cd frontend
npm install

# Local development (connects to local Docker backend at localhost:8001)
NEXT_PUBLIC_BACKEND_URL=http://localhost:8001 npm run dev
# → http://localhost:3000
# REST API calls go to /api/v1/* (same-origin), proxied to localhost:8001 via next.config.ts rewrites
# WebSocket connects directly to ws://localhost:8001/api/v1/chat/ws/{clientId}

# Local development (connects to production backend — default, no env var needed)
npm run dev

# Type check
npx tsc --noEmit

# Run tests
npm test

# Production build
npm run build
npm start
```

**Login credentials (dev):** `test@example.com` / `CHANGE_ME`

---

## Project Structure

```
frontend/
├── src/
│   ├── app/                          # Next.js App Router
│   │   ├── layout.tsx                # Root layout (font, metadata, SEO)
│   │   ├── providers.tsx             # QueryClientProvider + ThemeProvider + Toaster
│   │   ├── page.tsx                  # Homepage (/)
│   │   ├── (auth)/                   # Public auth pages
│   │   │   ├── layout.tsx            # Auth layout (branded bg + Framer Motion entrance)
│   │   │   ├── login/page.tsx        # Login (email/password, eye toggle, forgot password link)
│   │   │   ├── register/page.tsx     # Register (email/password, strength meter, confetti)
│   │   │   ├── forgot-password/page.tsx  # Email form → "Check your email" success
│   │   │   ├── reset-password/page.tsx   # Token-based password reset + strength meter
│   │   │   └── oauth/callback/page.tsx   # OAuth redirect landing (spinner → auth store → redirect)
│   │   ├── (marketing)/              # Public marketing pages (SEO, no auth)
│   │   │   ├── layout.tsx            # Marketing layout (nav + footer)
│   │   │   ├── about/page.tsx        # About page (features, how it works, pricing, CTA — moved from landing)
│   │   │   ├── pricing/page.tsx      # Pricing tiers + FAQ schema
│   │   │   ├── features/page.tsx     # Features overview (6 cards)
│   │   │   ├── features/*/page.tsx   # 6 detail pages (rag-pipeline, multimodal, studio, knowledge-graph, visual-search, connectors)
│   │   │   ├── use-cases/page.tsx    # Use cases overview (5 verticals)
│   │   │   └── use-cases/*/page.tsx  # 5 detail pages (healthcare, legal, finance, education, research)
│   │   └── (protected)/              # Auth-guarded pages
│   │       ├── layout.tsx            # Auth guard + hydration check
│   │       ├── chat/
│   │       │   ├── page.tsx          # Chat (new session)
│   │       │   ├── _components/ChatPageContent.tsx  # Shared chat UI
│   │       │   └── sessions/[sessionId]/page.tsx    # Existing session
│   │       ├── documents/
│   │       │   ├── page.tsx          # Document list + folders
│   │       │   └── upload/page.tsx   # File upload
│   │       ├── studio/               # Renamed from workflows/ (Feb 24)
│   │       │   ├── page.tsx          # Studio hub (templates, AI bar, sidebar)
│   │       │   ├── loading.tsx       # Route loading state
│   │       │   └── history/
│   │       │       ├── page.tsx      # Execution history
│   │       │       └── [id]/page.tsx # Execution detail
│   │       ├── analytics/            # DELETED (Feb 26) — redirects to /settings?tab=usage
│   │       └── settings/page.tsx     # Unified settings (profile, appearance, workspace, system)
│   │
│   ├── components/
│   │   ├── ui/                       # 30+ shadcn/Radix primitives
│   │   ├── chat/                     # Chat UI (bubbles, input, panels)
│   │   ├── documents/                # Doc list, upload, folders
│   │   ├── citations/                # Inline citation markers + popovers
│   │   ├── workflows/                # Studio components (builder, sidebar, AI bar, execution). Dir name unchanged — internal
│   │   ├── intelligence/             # AI analysis tool components
│   │   ├── analytics/                # DELETED (Feb 26) — components removed
│   │   ├── admin/                    # Admin components (reused in unified settings page, incl. superuser-users + superuser-organizations)
│   │   ├── seo/                      # SEO components (JsonLd)
│   │   ├── marketing/                # Marketing components (MarketingNav, Footer, FadeIn/StaggerContainer/StaggerItem animation wrappers)
│   │   ├── connectors/               # Third-party connector UI (file picker, status badge)
│   │   ├── settings/                 # Settings components (profile, appearance, usage, sidebar, connected apps)
│   │   ├── homepage/                 # Landing page cards
│   │   ├── session/                  # Q&A pair display, source cards
│   │   ├── layouts/                  # TopNav, MobileNav, PageShell (shared layout)
│   │   ├── layout/                   # PageContainer, BackButton, etc.
│   │   ├── shared/                   # ExportModal
│   │   ├── error/                    # ErrorBoundary
│   │   └── theme-provider.tsx        # Dark/light/system theme context
│   │
│   ├── features/
│   │   └── (research/ — DELETED, merged into Chat)
│   │
│   ├── stores/                       # Zustand stores (CLIENT-ONLY state after TanStack Query migration)
│   │   ├── auth-store.ts             # User + isAuthenticated (persisted)
│   │   ├── chat-store.ts             # WS streaming, messages, selectedDocIds, webSearchEnabled (slimmed — server queries/mutations extracted)
│   │   ├── documents-store.ts        # selectedFolderId, breadcrumbs, searchQuery, sortBy, viewMode, uploadQueue (slimmed — server CRUD extracted)
│   │   ├── workflow-store.ts         # selectedVertical, executionStatus (slimmed — server fetching extracted)
│   │   └── workflow-builder-store.ts # view, generateAndRunState, runConfig, activeTool (slimmed)
│   │   # DELETED (Feb 23): analytics-store, admin-store, intelligence-store, connectors-store, evaluation-store — all server state migrated to TanStack Query hooks
│   │
│   ├── hooks/
│   │   ├── queries/                  # TanStack Query hooks (server state — auto-fetch, cache, dedup)
│   │   │   ├── use-documents-queries.ts  # useDocumentsQuery, useFolderTreeQuery, useUploadLimitsQuery
│   │   │   ├── use-chat.ts               # useChatSessionsQuery
│   │   │   ├── use-usage.ts              # useUsageQuota, useUsageTrend, usePopularDocuments (org-scoped usage)
│   │   │   ├── use-evaluation.ts         # useEvaluationQuery
│   │   │   ├── use-admin.ts              # useUsersQuery, useOrgsQuery, useSuperuserUsersQuery, useSuperuserOrgsQuery
│   │   │   ├── use-intelligence.ts       # useRAGConfigQuery, usePromptsQuery, useEntitiesQuery, etc.
│   │   │   ├── use-connectors.ts         # useConnectorProvidersQuery, useConnectorQuotaQuery, useConnectorBrowse
│   │   │   └── use-workflows.ts          # useWorkflowsQuery, useWorkflowExecutionQuery, useWorkflowQuotaQuery, useSavedWorkflowsInfinite
│   │   ├── mutations/                # TanStack Mutation hooks (server writes — optimistic updates, cache invalidation)
│   │   │   ├── use-document-mutations.ts     # useUploadDocument, useDeleteDocument, useCreateFolder, etc.
│   │   │   ├── use-chat-mutations.ts         # useSubmitFeedback
│   │   │   ├── use-admin-mutations.ts        # useUpdateUser, useCreateOrg, etc.
│   │   │   ├── use-intelligence-mutations.ts # useExtractEntities, useClassifyDocument, useSummarize, etc.
│   │   │   ├── use-connector-mutations.ts    # useImportConnectorItems, useDisconnectProvider
│   │   │   └── use-workflow-mutations.ts     # useExecuteWorkflow, useCancelExecution, useDeleteCustomWorkflow, etc.
│   │   ├── use-chat-orchestration.ts # Shared chat logic (WS, sessions, send, attachments)
│   │   ├── use-chat-context.ts       # Context-aware placeholder, suggestions, empty state
│   │   ├── use-chat-websocket.ts     # WS connection manager
│   │   ├── use-studio-suggestion.ts # Smart Chat→Studio suggestion (dual trigger, current exchange classifier)
│   │   ├── use-file-attachment.ts    # Inline attachment state (files, URLs, YouTube)
│   │   └── use-export.ts             # CSV/JSON/PDF export
│   │
│   ├── config/
│   │   └── chat-confidence.ts        # Confidence thresholds (fetched from backend API)
│   │
│   ├── lib/
│   │   ├── api.ts                    # Configured axios instance
│   │   ├── api-client.ts             # ApiClient class with interceptors
│   │   ├── api-transformer.ts        # snake_case <-> camelCase
│   │   ├── query-client.ts           # TanStack QueryClient singleton (staleTime: 60s, gcTime: 5min, retry: 2)
│   │   ├── query-keys.ts             # Query key factory (documents, chat, workflows, usage, intelligence, connectors, admin, evaluation)
│   │   ├── workflow-api.ts           # Workflow-specific API helpers
│   │   ├── studio-suggestion-classifier.ts # Pure intent classifier (9 rules, exponential confidence, Chat→Studio)
│   │   ├── connectors-api.ts         # Connectors API client (browse, import, connect/disconnect)
│   │   ├── analytics.ts              # PostHog + GA4 dual-send (initAnalytics, identifyUser, trackEvent, resetAnalytics)
│   │   ├── sentry.ts                 # Sentry error tracking — @sentry/browser (initSentry, setSentryUser, clearSentryUser, captureException)
│   │   ├── logger.ts                 # Client-side logging
│   │   └── utils.ts                  # cn() helper (clsx + tailwind-merge)
│   │
│   ├── types/
│   │   ├── chat.ts                   # Message, Session, ChatState
│   │   ├── citations.ts              # SourceAttribution
│   │   ├── chat-extended.ts          # Extended chat types
│   │   └── unified-sessions.ts       # Unified session types
│   │
│   └── styles/
│       └── globals.css               # CSS variables, brand colors, animations, utilities
│
├── package.json
├── next.config.ts                    # API proxy rewrites, redirects, @next/bundle-analyzer wrapper
├── tailwind.config.js                # Theme, colors, plugins
├── tsconfig.json                     # TypeScript config
├── postcss.config.js
└── eslint.config.js
```

---

## Routing & Pages

### Public Routes

| Path | File | Description |
|------|------|-------------|
| `/` | `app/page.tsx` | Dual-mode: unauth → LandingHero (logo + search bar only), auth → redirect to `/chat`. **Sep 14**: removed "Learn more about Leepi" link and footer (© / About / Pricing / Privacy / Terms); `/about`, `/pricing`, `/privacy`, `/terms` pages and `data/pricing.ts` deleted |
| `/features` | `app/(marketing)/features/page.tsx` | Features overview — 6 cards linking to detail pages. FAQPage + BreadcrumbList JSON-LD |
| `/features/[slug]` | `app/(marketing)/features/*/page.tsx` | 6 feature detail pages (rag-pipeline, multimodal, studio, knowledge-graph, visual-search, connectors). Each: highlights, FAQ, CTA |
| `/use-cases` | `app/(marketing)/use-cases/page.tsx` | Use cases overview — 5 vertical cards linking to detail pages |
| `/use-cases/[slug]` | `app/(marketing)/use-cases/*/page.tsx` | 5 use-case detail pages (healthcare, legal, finance, education, research). Each: capabilities, templates, FAQ, CTA |
| `/login` | `app/(auth)/login/page.tsx` | Login — email/password, eye toggle, "Forgot password?" link, remember me checkbox. **FH1 fix (Mar 5)**: `getSafeRedirect()` validates `?redirect=` param starts with `/` and not `//` — prevents open redirect to attacker-controlled URLs. **Apr 3**: Google OAuth button removed (not functional) |
| `/register` | `app/(auth)/register/page.tsx` | Registration — email/password, strength meter with requirement checklist, confetti on success. **Apr 3**: Google OAuth button removed (not functional) |
| `/forgot-password` | `app/(auth)/forgot-password/page.tsx` | Forgot password — email form → "Check your email" success state |
| `/reset-password` | `app/(auth)/reset-password/page.tsx` | Reset password — `?token=xxx`, new password + confirm with strength meter |
| `/oauth/callback` | `app/(auth)/oauth/callback/page.tsx` | OAuth redirect landing — spinner, `/auth/me` fetch, auth store population, redirect. **FH1 fix (Mar 5)**: same `getSafeRedirect()` redirect validation |
| `/share/[token]` | `app/share/[token]/page.tsx` | Public workflow result viewer — branded minimal layout, SmartCardRenderer, DownloadHub dropdown (PDF/CSV/PPTX/TXT). No auth required (token IS the auth). Outside `(protected)` route group |
| `/share/chat/[token]` | `app/share/chat/[token]/page.tsx` | Public chat session viewer — message bubbles with citations, branded layout. No auth required. Outside `(protected)` route group |

### Protected Routes (require authentication)

| Path | File | Description |
|------|------|-------------|
| `/chat` | `app/(protected)/chat/page.tsx` | Chat — two-panel layout (sessions, chat). Document scoping via "+" attachment menu → "From library" → DocumentSelectorModal (**Apr 7**: renamed "Select Files", shows only completed files, "Select all / Select none" links, "Web Search" button syncs toggle, `page_size=100` for full file list). Includes Auto Report, PDF Report, charts (merged from Research) |
| `/chat/sessions/:id` | `app/(protected)/chat/sessions/[sessionId]/page.tsx` | Existing chat session |
| `/documents` | `app/(protected)/documents/page.tsx` | Knowledge Base — document, image, audio & video source list with folder tree |
| `/documents/upload` | `app/(protected)/documents/upload/page.tsx` | Drag & drop file upload |
| `/research` | — | **REMOVED** (redirects to `/chat` via `next.config.ts`) |
| `/studio` | `app/(protected)/studio/page.tsx` | **Renamed from `/workflows` (Feb 24).** Unified Studio hub — **chat-mirror two-panel layout** (sidebar with saved workflows "My Creations" on desktop `lg+`, mobile dropdown toggle). Builder landing (2-tab layout: **NanoApps** \| Tools, `ChatInput variant="studio"` with rotating placeholder + "+" attachment menu + "Generate & Run" button). **NanoApps tab** (Mar 25): 12 app type cards (Kanban, Bug Tracker, Checklist, Flashcards, Quiz, Expense Tracker, Study Planner, Data Table, Summary, Comparison, Contract Review, Meeting Notes) — click pre-fills AI bar prompt. `NANO_APP_TYPES` in `builder/types.ts`. Replaces old Templates tab. **Interactive sections** (Mar 25): checklist items clickable (toggle passed), table cells editable inline (click→input), add/delete rows. All edits persist via `PATCH /executions/{id}/sections/{sectionId}` → `workflowApi.updateSection()`. 20 backend pre-builts hidden via `HIDDEN_WORKFLOWS`, custom workflows in sidebar only. **One-time rename banner** (`StudioRenameBanner`) shown on first visit. **Visual builder fully removed** (Feb 20): React Flow canvas deleted. Only NL-LLM generation remains |
| `/studio/history` | `app/(protected)/studio/history/page.tsx` | Execution history list |
| `/studio/history/:id` | `app/(protected)/studio/history/[id]/page.tsx` | Execution detail |
| `/analytics` | — | **DELETED** (redirects to `/settings?tab=usage` via `next.config.ts`) |
| `/settings` | `app/(protected)/settings/page.tsx` | Unified settings — sidebar with Account (Profile, Appearance, **Usage** — org-scoped stat cards), Workspace (General, Members, **Apps** — org admin+), System (Overview, **Users** — cross-org user management, **Organizations** — cross-org org management with tier override, Logs, Evaluation — superuser). URL state: `?tab=profile` default. Usage tab: 4 stat cards (docs/storage/queries/tokens) with progress bars + tier badge + upgrade CTA + top queried sources. Users/Organizations tabs: dynamic imports, superuser-only |

### Auth Guard

The `(protected)/layout.tsx` handles authentication:
1. Waits for Zustand persist hydration via `persist.hasHydrated()` + `onFinishHydration()` callback (`storeReady`)
2. Runs `apiClient.silentRefresh()` regardless of `isAuthenticated` (handles both returning users and hydration race). If refresh succeeds but Zustand has no user, restores from `/auth/me` (`authReady`)
3. Redirect to `/login?redirect=...` fires ONLY after both `storeReady` AND `authReady` are true — prevents the brief `isAuthenticated=false` window during Zustand rehydration from triggering spurious logout
4. While waiting: shows blank `bg-background` div (no children rendered)
5. If authenticated after both checks: renders children inside `<PageShell>`

**Public share pages bypass the auth guard.** `/share/[token]` and `/share/chat/[token]` live outside the `(protected)` route group — they have their own minimal branded layout (`share/[token]/layout.tsx`) with no sidebar or auth check. The share token itself serves as authorization.

### Backward-Compat Redirects (next.config.ts)

Old `/dashboard/*` paths redirect permanently to their new equivalents:
- `/dashboard` → `/`
- `/dashboard/chat` → `/chat`
- `/dashboard/documents` → `/documents`
- `/chat/new` → `/chat` (temporary redirect)

---

## API Proxy Architecture

### Why: Third-Party Cookie Blocking

Chrome (and other browsers) block third-party cookies when the frontend and backend are on different eTLD+1 domains. In production, Vercel (`leepi.ai`) and Railway (`api.example.com`) are different origins. The `SameSite=None; Secure` cookies set by the backend are treated as third-party and silently dropped by Chrome, breaking authentication.

### Solution: Next.js Rewrites Proxy

All REST API calls now go through the **same origin** via Next.js rewrites. The browser sees `/api/v1/*` requests to `leepi.ai` — same origin — so auth cookies are first-party and always sent.

```
Browser → GET /api/v1/documents → Vercel (same origin, cookies sent as first-party)
         → Next.js rewrites → https://railway-backend.up.railway.app/api/v1/documents
         ← Response proxied back to browser
```

### Configuration (`next.config.ts`)

```typescript
async rewrites() {
  const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL
  if (!backendUrl) {
    throw new Error(
      'NEXT_PUBLIC_BACKEND_URL env var is required. '
      + 'Set it in .env.local (e.g. http://localhost:8001) or Vercel dashboard.'
    )
  }
  return [
    {
      source: '/api/v1/:path*',
      destination: `${backendUrl}/api/v1/:path*`,
    },
  ]
},
```

> **Breaking change (Mar 27)**: `NEXT_PUBLIC_BACKEND_URL` is now **required** — no longer falls back to production URL. Set it in `.env.local` for local dev or in Vercel dashboard for deployments.

### Frontend API Client (`lib/api.ts`)

```typescript
// Hardcoded to same-origin path — Next.js rewrites handle the proxy
const baseURL = '/api/v1'
```

`NEXT_PUBLIC_API_URL` is **no longer used**. The `baseURL` is always `/api/v1` (relative, same-origin). The rewrite destination is configured via `NEXT_PUBLIC_BACKEND_URL` in `next.config.ts`.

### Trailing Slash Gotcha (Vercel + FastAPI)

**CRITICAL**: Vercel's default `trailingSlash: false` strips trailing slashes via 308 redirect. If a FastAPI route uses `@router.get("/")` at a prefix like `/api/v1/agents`, calling `/api/v1/agents` triggers a FastAPI 307 redirect to `/api/v1/agents/`, but Vercel then 308-redirects back — infinite loop (`ERR_TOO_MANY_REDIRECTS`). Fix: use `@router.get("")` (empty string) on the backend, and call `/agents` (no trailing slash) from the frontend. Never rely on FastAPI's `redirect_slashes` when behind Vercel proxy.

### WebSocket: Direct Connection (Not Proxied)

Next.js rewrites do **not** support WebSocket upgrade. The `useChatWebSocket` hook connects directly to the backend:

```typescript
const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL
  || 'https://api.example.com'
const url = deriveWsUrl(`${backendUrl}/api/v1`, clientId)
// → wss://api.example.com/api/v1/chat/ws/{clientId}
```

WebSocket auth still uses cookies with `SameSite=None; Secure` (cross-origin). This works because WebSocket upgrade requests are not subject to the same third-party cookie blocking as fetch/XHR.

### Environment Variable Change

| Old | New | Used By |
|-----|-----|---------|
| `NEXT_PUBLIC_API_URL` | **Removed** | — |
| — | `NEXT_PUBLIC_BACKEND_URL` | `next.config.ts` (rewrite destination), `use-chat-websocket.ts` (direct WS connection) |
| — | `NEXT_PUBLIC_SHOW_CHAT_METADATA` | `message-bubble.tsx` — shows dev metadata footer (latency, confidence, strategy, tokens). Default: hidden |

Default value (when env var not set): `https://api.example.com`

### Key Rules

1. **Never set `baseURL` to a full backend URL** in `api.ts` — it must be `/api/v1` (same-origin, proxied)
2. **WebSocket must connect directly** — Next.js rewrites don't support WS upgrade
3. **`NEXT_PUBLIC_BACKEND_URL`** is the single source of truth for the backend origin (used by both the rewrite proxy and WebSocket)
4. **Local dev with Docker**: Set `NEXT_PUBLIC_BACKEND_URL=http://localhost:8001` to proxy API calls to the local backend

---

## API Layer (FE-BE Wiring)

### Architecture

**After TanStack Query Migration (Feb 23):**
```
React Component
    → useXxxQuery() or useXxxMutation()       # TanStack Query hook
        → api.get/post(...)                    # Axios call
            → ApiClient interceptors:
                1. camelCase → snake_case (request body)
                2. Trailing slash normalization
                3. Inject X-User-Id, X-Org-Id headers
                4. httpOnly cookie sent automatically
            → FastAPI backend
                ← JSON response (snake_case)
            ← ApiClient interceptors:
                5. snake_case → camelCase (response body)
                6. Performance logging
                7. 401 → auto-refresh (2 attempts) → logout only if both fail
        ← TanStack Query cache updated (auto-dedup, stale-while-revalidate)
    ← Component re-renders via query subscription

Zustand (client-only state):
    → UI selections (selectedFolderId, viewMode, webSearchEnabled)
    → Transient state (uploadQueue progress, WS streaming tokens)
    → No server data fetching — all moved to TanStack Query
```

### Key Files

| File | Purpose |
|------|---------|
| `lib/api.ts` | Exports configured axios instance + `apiClient` class instance |
| `lib/api-client.ts` | `ApiClient` class with all interceptors + proactive token refresh |
| `lib/api-transformer.ts` | `snakeToCamel()`, `camelToSnake()`, recursive key transformers. **FM2 fix (Mar 5)**: Prototype pollution filter — `__proto__`, `constructor`, `prototype` keys blocked during transformation |

**Timeouts**: All API requests have a 30-second timeout (`timeout: 30000` in `DEFAULT_CONFIG`). Backend hangs no longer cause infinite frontend spinners.

### snake_case <-> camelCase Transformation

**This is the #1 FE-BE quirk.** The backend uses Python `snake_case`, the frontend uses JS `camelCase`. This is handled automatically by axios interceptors:

- **Requests:** `{ documentId: "abc" }` → `{ document_id: "abc" }` (auto)
- **Responses:** `{ org_id: "xyz" }` → `{ orgId: "xyz" }` (auto)
- **FormData:** Skipped (file uploads go as-is)
- **Binary data (Blob/ArrayBuffer):** Skipped — both `transformResponseKeys` and the interceptor guard check `instanceof Blob` / `instanceof ArrayBuffer` before transforming. This is critical for all binary downloads (PDF, CSV, PPTX exports via `responseType: 'blob'`). Without this guard, `Object.keys(blob)` returns `[]` and the Blob gets destroyed into `{}`. Defense-in-depth: both the transformer function AND the interceptor have independent guards.

**IMPORTANT:** The WebSocket path does NOT go through axios interceptors. WS messages arrive in raw `snake_case` from the backend. The `chat-store.ts` has a `mapCitations()` function that handles both `snake_case` and `camelCase` keys for WS citation payloads.

**IMPORTANT:** When defining TypeScript interfaces for API responses, always use **camelCase** field names (matching the auto-transformed output), NOT the backend's snake_case. Example: `GenerateAndRunResponse` must use `executionId` not `execution_id`, `customWorkflowId` not `custom_workflow_id`. The axios interceptor transforms all response keys automatically — accessing snake_case fields returns `undefined`. This also applies to OAuth responses: `authorizationUrl` not `authorization_url` (Feb 26 fix — login/register pages navigated to `/undefined` because `data.authorization_url` was undefined after camelCase transform).

### Trailing Slash Quirk

FastAPI redirects `POST /documents` → `POST /documents/` with a 307 (losing the body). The `ApiClient` auto-appends `/` for endpoints listed in `trailingSlashEndpoints` (currently: `/documents`).

### Headers Sent on Every Request

| Header | Source | Purpose |
|--------|--------|---------|
| `Cookie` (httpOnly) | Browser automatic | JWT access token |
| `X-User-Id` | `useAuth().user.id` | Backend request tracing |
| `X-Org-Id` | `useAuth().user.orgId` | Multi-tenant scoping |
| `Content-Type` | `application/json` | Default for all requests |

**Note:** No `Authorization: Bearer` header. JWT is in an httpOnly cookie.

### Error Handling (Layered — Feb 24 Reliability Hardening)

4-layer defense-in-depth error handling:

1. **Axios interceptor** (`api-client.ts`): Categorized by status code. 401 → auto token refresh (subscriber queue for concurrent 401s, retry original request on success, logout on refresh failure). 403 → "Access denied" toast. 429 → rate limit toast with `Retry-After` parsing. 500/502/503/504 → "Server error" toast. Network errors → "Connection error" toast. All toasts use Sonner `id` for deduplication (prevents toast storms). `_skipErrorInterceptor` flag on refresh/logout requests to prevent loops.
2. **TanStack Query** (`query-client.ts`): `QueryCache.onError` (skipped if `query.meta.skipGlobalError`), `MutationCache.onError` (skipped if mutation has its own `onError`)
3. **Route error boundaries**: `error.tsx` in chat/documents/studio/settings, each wrapping `<ErrorBoundary>` with Next.js `error`/`reset` props
4. **Global error boundary** (`global-error.tsx`): Standalone HTML (no shared imports — layout may be broken), inline styles, "Try again" / "Go home" buttons

**Auth store logout** (`auth-store.ts`): Calls backend `POST /auth/logout` (best-effort via dynamic import to avoid circular dep) before clearing local state.

**Toast config** (`providers.tsx`): `visibleToasts={3}`, `duration: 5000ms` — prevents toast stacking during cascading failures.

### Tier-Limit Upgrade Nudges (Feb 28)

All tier-gated features now return HTTP **402** with structured `{detail, error_code: "TIER_LIMIT", required_tier, feature}` JSON. The frontend detects and renders upgrade CTAs instead of generic "server error" toasts.

**Utilities** (`lib/error-utils.ts`):
- `isTierLimitError(error)` — checks `status === 402 && error_code === "TIER_LIMIT"`
- `getTierLimitInfo(error)` — extracts `{message, requiredTier, feature}` with safe defaults
- `getTierDisplayName(tier)` — maps `"starter"` → `"Starter ($15/mo)"`, `null` → `"a higher plan"`

**Pattern** (used in all `onError` handlers):
```typescript
if (isTierLimitError(error)) {
    const info = getTierLimitInfo(error)
    toast.error('Upgrade required', {
        description: info.message,
        action: {
            label: `Upgrade to ${getTierDisplayName(info.requiredTier)}`,
            onClick: () => { window.location.href = '/settings?tab=usage' },
        },
        duration: 8000,
    })
}
```

**Wired in**: `use-document-mutations.ts` (upload + URL ingest), `workflow-builder-store.ts` (generate-and-run), `workflow-store.ts` (execute workflow).

**Why HTTP 402?** The `api-client.ts` interceptor handles 401/403/429/5xx with generic toasts. 402 is NOT intercepted, so component-level `onError` handlers can show context-specific upgrade CTAs without the interceptor's generic toast interfering.

### Backend Resilience (Feb 17 — Phase 2)

The backend has hardened error handling that directly impacts frontend behavior:

**Search resilience:** Hybrid search (`asyncio.gather` with `return_exceptions=True`) degrades gracefully — if semantic search (OpenAI embeddings) fails, BM25 (PostgreSQL FTS) results are returned alone, and vice versa. The frontend always gets search results unless both engines fail simultaneously.

**Document processing:** Failed chunk indexing now correctly sets document `status=FAILED` (previously could silently succeed with 0 searchable chunks). The frontend should show appropriate status indicators when polling documents.

**Timeouts on all external calls:**
- Redis cache: 5s socket timeout (prevents indefinite hangs on cache operations)
- LlamaParse extraction: 120s timeout (prevents stuck document processing)
- Jina v2 cross-encoder reranker: 30s client timeout (prevents stuck search reranking)
- Frontend API: 30s timeout (already in place via `DEFAULT_CONFIG`)

**Retry with backoff:** Vision captioning (GPT-4o) and audio transcription (Whisper) now retry on 429/5xx with exponential backoff (3 attempts). This means multimodal document processing is more reliable — fewer "captioning unavailable" / "transcription failed" errors reaching the frontend.

**Background task error visibility:** Workflow execution failures, evaluation task failures, and analytics aggregation errors are now logged (previously silently swallowed). No frontend change needed, but debugging backend issues is easier.

---

## Authentication

### Login Flow (Email/Password)

```
1. User submits email/password on /login page
2. POST /auth/login → backend validates credentials
3. Backend sets httpOnly cookie:
   Set-Cookie: access_token=<JWT>; HttpOnly; Secure; SameSite=None; Path=/
   Set-Cookie: refresh_token=<JWT>; HttpOnly; Secure; SameSite=None; Path=/
4. GET /auth/me → fetch user info (cookies sent automatically)
5. auth-store.login(user) → persists user to localStorage
6. Redirect to / or ?redirect= param
```

### Google OAuth Flow

**REMOVED from UI (Apr 3)** — Google OAuth buttons removed from login and register pages because the flow was not functional. Backend endpoints and `/oauth/callback` page still exist but are unreachable from the UI. The `OAuthButton` component and callback page remain as dead code for potential future re-enablement.

### Forgot Password Flow

```
1. User clicks "Forgot password?" on /login → navigates to /forgot-password
2. User submits email → POST /auth/password/reset/request
3. Backend always returns success (security — doesn't reveal if email exists)
4. Frontend shows "Check your email" success state
5. User clicks reset link in email → /reset-password?token=xxx
6. User enters new password + confirm → POST /auth/password/reset/verify
7. Backend validates token, resets password, revokes all sessions
8. Frontend redirects to /login with success toast
Note: Email delivery handler not yet implemented — frontend pages are ready
```

### Auth Store (`stores/auth-store.ts`)

```typescript
interface User {
    id: string
    name: string
    email: string
    orgId: string
    is_superuser?: boolean
}

interface AuthState {
    user: User | null
    isAuthenticated: boolean
    login: (user: User) => void
    logout: () => void
}
```

- **Persistence:** `localStorage` key `auth-storage` (Zustand persist middleware)
- **Token storage:** httpOnly cookie only — NOT accessible to JavaScript
- **User object:** Only UI metadata (id, name, email, orgId) in localStorage
- **Logout cleanup:** `logout()` calls `useChat.getState().clearAll()` to clear all persisted chat state from localStorage — prevents cross-user data leaks on shared devices

### Token Refresh (Proactive + Reactive)

The `ApiClient` class manages token lifecycle with two complementary strategies:

```
Proactive (timer-based):
  Login success → read expiresIn → scheduleProactiveRefresh(expiresIn)
    → Timer fires at 75% of TTL (min 60s)
    → POST /auth/refresh (undefined body, cookie carries refresh_token)
    → Success: schedule next refresh cycle
    → Failure: silent — reactive handler is the fallback

Reactive (401-based):
  Any API call returns 401 → attemptRefreshWithRetry()
    → Attempt 1: POST /auth/refresh
    → Failure: wait 1s → Attempt 2: POST /auth/refresh
    → Both fail: POST /auth/logout + auth-store.logout() + redirect to /login
    → Concurrent 401s: subscriber queue (only one refresh in flight)

Mount-time (returning users + hydration race fix):
  Protected layout mounts + storeReady (regardless of isAuthenticated)
    → apiClient.silentRefresh() (one-shot via useRef guard)
    → If success but !isAuthenticated: api.get('/auth/me') → login() to restore Zustand
    → .finally(() => setAuthReady(true))
    → Redirect requires BOTH storeReady AND authReady
```

**Key files:** `api-client.ts` (ApiClient class), `api.ts` (exports `apiClient` instance), `login/page.tsx` (starts cycle), `(protected)/layout.tsx` (mount-time refresh).

**IMPORTANT:** Always send `undefined` (not `{}`) as body for `POST /auth/refresh`. The backend's `RefreshTokenRequest` has a required `refresh_token` field — sending `{}` risks a 422 validation error. Sending `undefined` omits the body entirely, so the backend falls through to the httpOnly cookie path.

### Quirks

1. **`is_superuser` uses snake_case** — This field comes from the backend and was never renamed. It's `user.is_superuser`, not `user.isSuperuser`. The axios transformer doesn't catch it because the user object is set directly from the login response's `user` field.

2. **Hydration timing** — The protected layout uses `useAuth.persist.hasHydrated()` + `onFinishHydration()` to wait for Zustand persist rehydration. On mount, `silentRefresh()` fires regardless of `isAuthenticated` — handles both returning users with expired access tokens AND the hydration race where `isAuthenticated` is briefly false before localStorage state is applied. If refresh succeeds but Zustand still has no user, it fetches `/auth/me` and calls `login()` to restore state. Redirect requires both `storeReady` AND `authReady`.

3. **Same-origin cookies via API proxy** — In production, REST API calls go through Next.js rewrites (`/api/v1/*` → backend). Cookies are first-party (same origin) so they're always sent. This replaced the previous cross-origin approach (`SameSite=None; Secure`) which Chrome began blocking. WebSocket still uses cross-origin cookies (`SameSite=None; Secure`) since Next.js rewrites don't support WS upgrade — this works because WS upgrades are not subject to the same third-party cookie blocking.

---

## WebSocket Chat Streaming

### Architecture

```
ChatPageContent
    → useChatWebSocket(callbacks) hook
        → Native WebSocket to wss://backend/api/v1/chat/ws/{clientId}
        → JWT cookie sent on upgrade (automatic)
    → chat-store.sendMessage(content, wsSendFn)
        → If WS connected: send via WebSocket
        → If WS disconnected: fallback to REST POST
```

### Protocol

```
Client → Server: { type: "subscribe", payload: { session_id: "..." } }
Client → Server: { type: "message", payload: { session_id, content, document_ids } }

Server → Client: { type: "start", payload: { message_id, session_id } }
Server → Client: { type: "token", payload: { token: "Hello", message_id } }  × N
Server → Client: { type: "sources", payload: { message_id, citations: [...] } }
Server → Client: { type: "done", payload: { message_id, total_tokens } }
```

### Hook (`hooks/use-chat-websocket.ts`)

```typescript
const { connect, disconnect, subscribe, sendMessage, isConnected, isReconnecting } = useChatWebSocket({
    onStart: (payload) => { /* create placeholder assistant message */ },
    onToken: (payload) => { /* append token to message content */ },
    onDone:  (payload) => { /* mark streaming complete */ },
    onSources: (payload) => { /* attach citations */ },
    onError: (payload) => { /* show toast */ },
    onReconnect: () => { /* re-fetch session messages via REST to reconcile state */ },
})
```

### URL Derivation

WebSocket connects directly to the backend (not through the Next.js proxy). The hook reads `NEXT_PUBLIC_BACKEND_URL` and converts it to a WebSocket URL:
- `https://api.example.com/api/v1` → `wss://api.example.com/api/v1/chat/ws/{clientId}`
- `http://localhost:8001/api/v1` → `ws://localhost:8001/api/v1/chat/ws/{clientId}`

If `NEXT_PUBLIC_BACKEND_URL` is not set, the hook requires it — **no more hardcoded fallback URL**. The previous Railway URL fallback was removed in the Mar 5 security audit (FM3) because it caused staging environments to silently send WebSocket traffic to production.

### WebSocket 403 Fix (Feb 17)

A critical bug caused ALL WebSocket connections to fail with HTTP 403 Forbidden. Root cause: the backend `get_llm_provider(**kwargs)` dependency function had `**kwargs` in its signature. FastAPI interprets `**kwargs` as a required query parameter `kwargs` for WS endpoints. Since WS clients never send `?kwargs=...`, FastAPI rejects the handshake with close code 1008 → uvicorn translates to HTTP 403. Fixed via a `_get_ws_llm_provider()` wrapper in the chat router. See [Troubleshooting](#websocket-returns-403-forbidden-on-handshake).

### Reconnection

- Exponential backoff with jitter: base delay (1s → 2s → 4s → ... → 30s max) + random 0–500ms jitter to prevent thundering herd on server restart
- Max 10 attempts, then stops
- Auth rejection (close code 4001) = no reconnect
- 30s ping keepalive to prevent Railway idle timeout
- **`isReconnecting` state** exposed for UI feedback — yellow banner with spinner shown during reconnection attempts
- **`onReconnect` callback** fires on successful reconnection (not first connect) — orchestration hook reloads current session messages via REST to reconcile any messages lost during disconnect

### Race Condition Guards (Feb 24)

- **`isStreaming` guard**: `sendMessage()` rejects with toast if a response is already streaming (prevents token interleaving from rapid-click)
- **`streamingMessageId` validation**: `onWsToken` and `onWsDone` callbacks verify `messageId` matches current `streamingMessageId` before applying — prevents stale tokens from a previous message corrupting the current one
- **Stuck streaming cleanup**: When WS disconnects mid-stream (`wsConnected` transitions `true→false` while `isStreaming=true`), streaming state is auto-cleared and a warning toast is shown — prevents frozen partial responses with no recovery path
- **Attachment preservation on send failure**: `clearAttachments()` only runs after successful `sendMessage()` — on failure, attachments are preserved so the user can retry
- Server-side rate limiting: 30 messages/min per connection, 50KB max message size

### REST Fallback

If WebSocket is disconnected, `sendMessage()` falls back to `POST /chat/sessions/{id}/messages`. This is the blocking path (3-15s wait). The WS path shows tokens in ~1s.

### Quirk: snake_case in WS Messages

WS messages arrive in raw `snake_case` (they don't go through the axios camelCase transformer). The `mapCitations()` function in `chat-store.ts` handles both:
```typescript
title: c.document_title || c.documentTitle || c.title || 'Unknown Source'
documentId: c.document_id || c.documentId
```

---

## State Management (TanStack Query + Zustand)

**Architecture** (Feb 23 migration): Server state lives in **TanStack Query v5** hooks (`useQuery`, `useMutation`, `useInfiniteQuery`). Zustand stores keep **only client-only state** (UI selections, toggles, transient UI like upload progress, WebSocket streaming tokens). 5 Zustand stores were fully deleted (all server state), 4 were slimmed down.

### Coexistence Rule

| Layer | Owns | Example |
|-------|------|---------|
| **TanStack Query** | API data, loading/error states, caching, request dedup, background refetch | Documents list, chat sessions, analytics, workflow executions |
| **Zustand** | UI selections, toggles, transient state, WS streaming tokens | `selectedFolderId`, `viewMode`, `webSearchEnabled`, `uploadQueue`, `isStreaming` |

### TanStack Query Infrastructure

| File | Purpose |
|------|---------|
| `lib/query-client.ts` | `QueryClient` singleton — `staleTime: 60s`, `gcTime: 5min`, `retry: 2`, `refetchOnWindowFocus: true`. SSR-safe (new client per request on server). `getQueryClient()` exported for non-React contexts (Zustand stores) |
| `lib/query-keys.ts` | Query key factory — typed key builders for all domains: `queryKeys.documents.byFolder(folderId)`, `queryKeys.chat.sessions()`, `queryKeys.workflows.execution(id)`, etc. Hierarchical for granular invalidation |
| `app/providers.tsx` | `QueryClientProvider` wraps the app (+ `ReactQueryDevtools` in dev) |

### Query Hooks (`hooks/queries/`)

| Hook | File | Pattern | Replaces |
|------|------|---------|----------|
| `useDocumentsQuery(folderId?)` | `use-documents-queries.ts` | `useQuery` with `enabled` | `documents-store.fetchDocuments()` |
| `useFolderTreeQuery()` | `use-documents-queries.ts` | `useQuery` | `documents-store.fetchFolderTree()` |
| `useUploadLimitsQuery()` | `use-documents-queries.ts` | `useQuery` | `documents-store.fetchUploadLimits()` |
| `useFolderSharesQuery(folderId)` | `use-documents-queries.ts` | `useQuery` with `enabled` | `documents-store.fetchFolderShares()` |
| `useChatSessionsQuery()` | `use-chat.ts` | `useQuery` | `chat-store.loadSessions()` |
| `useUsageQuota()` | `use-usage.ts` | `useQuery` (staleTime 60s) | *NEW* — org-scoped usage via `GET /billing/quota` |
| `usePopularDocuments(limit)` | `use-usage.ts` | `useQuery` with `enabled` | *NEW* — `GET /analytics/documents/popular` |
| `useSuperuserUsersQuery(page, search)` | `use-admin.ts` | `useQuery` | *NEW* — cross-org user list `GET /users` |
| `useSuperuserOrgsQuery(page, search)` | `use-admin.ts` | `useQuery` | *NEW* — cross-org org list `GET /admin/orgs` |
| `useEvaluationRuns()` | `use-evaluation.ts` | `useQuery` | `evaluation-store.fetchRuns()` |
| `useUsersQuery(page)` | `use-admin.ts` | `useQuery` | `admin-store.fetchUsers()` |
| `useOrgsQuery()` | `use-admin.ts` | `useQuery` | `admin-store.fetchOrgs()` |
| `useOrgLimitsQuery(orgId)` | `use-admin.ts` | `useQuery` (`enabled: !!orgId`) | *NEW* — superuser org limits |
| `useBillingInfoQuery(orgId)` | `use-admin.ts` | `useQuery` | billing info for org settings |
| `useRAGConfigQuery()` | `use-intelligence.ts` | `useQuery` | `intelligence-store.fetchRAGConfig()` |
| `usePromptsQuery()` | `use-intelligence.ts` | `useQuery` | `intelligence-store.fetchPrompts()` |
| `useConnectorProvidersQuery()` | `use-connectors.ts` | `useQuery` | `connectors-store.fetchProviders()` |
| `useConnectorBrowse(provider)` | `use-connectors.ts` | `useInfiniteQuery` (cursor pagination) | `connectors-store.browse()` + `browseMore()` |
| `useWorkflowsQuery(vertical)` | `use-workflows.ts` | `useQuery` | `workflow-store.fetchWorkflows()` |
| `useWorkflowExecutionQuery(id)` | `use-workflows.ts` | `useQuery` with polling `refetchInterval` | `workflow-store.pollExecution()` |
| `useSavedWorkflowsInfinite()` | `use-workflows.ts` | `useInfiniteQuery` | `workflow-store.fetchSavedWorkflows()` + `fetchMore()` |

### Mutation Hooks (`hooks/mutations/`)

| Hook | File | On Success |
|------|------|------------|
| `useUploadDocument()` | `use-document-mutations.ts` | Invalidates `documents.all` |
| `useDeleteDocument()` | `use-document-mutations.ts` | Invalidates `documents.all` |
| `useCreateFolder()` | `use-document-mutations.ts` | Invalidates `documents.tree` |
| `useSubmitFeedback()` | `use-chat-mutations.ts` | Updates message in Zustand store (bridge pattern) |
| `useExecuteWorkflow()` | `use-workflow-mutations.ts` | Invalidates `workflows.executions` |
| `useDeleteCustomWorkflow()` | `use-workflow-mutations.ts` | Invalidates `workflows.custom` |
| `useImportConnectorItems()` | `use-connector-mutations.ts` | Invalidates `documents.all` |
| `useChangeTierMutation()` | `use-admin-mutations.ts` | Invalidates `admin.orgs` + `admin.orgLimits(orgId)` |
| `useAdminUpdateUser()` | `use-admin-mutations.ts` | `PATCH /users/{id}`, invalidates `admin.all` |
| `useAdminDeleteUser()` | `use-admin-mutations.ts` | `DELETE /users/{id}`, invalidates `admin.all` |
| `useCreatePortalSession()` | `use-admin-mutations.ts` | Opens Stripe portal URL |

### Zustand Stores (Client-Only State After Migration)

| Store | File | Persistence | State Remaining |
|-------|------|-------------|-----------------|
| **Auth** | `auth-store.ts` | `auth-storage` | User profile, isAuthenticated. **Unchanged** — pure client state |
| **Chat** | `chat-store.ts` | `chat-storage` (only `webSearchEnabled`) | Messages, WS streaming, currentSessionId, selectedDocumentIds, webSearchEnabled. **Slimmed**: removed `loadSessions`, `submitFeedback`, `autoGenerateReport`, `fetchReportLimits`, `generateSessionReport`, `isGeneratingReport`, `reportLimits`. Sessions come from `useChatSessionsQuery()`. `createSession` invalidates TanStack cache via `getQueryClient()` |
| **Documents** | `documents-store.ts` | — | selectedFolderId, breadcrumbs, searchQuery, sortBy, viewMode, uploadQueue. **Slimmed**: removed `fetchDocuments`, `fetchFolderTree`, `fetchUploadLimits`, `documents`, `folderTree`, `uploadLimits`, `isLoading`. All CRUD operations moved to mutation hooks |
| **Workflow** | `workflow-store.ts` | — | selectedVertical, executionStatus. **Slimmed**: removed all fetch/poll actions |
| **Workflow Builder** | `workflow-builder-store.ts` | — | view (`landing\|run\|results\|tool\|agent-input`), generateAndRunState, runConfig, activeTool, **agent state**: activeAgent, agentSources, agentPrompt, agentOptions, agentRunState. Actions: startAgent, addAgentSource, removeAgentSource, setAgentPrompt, setAgentOption, runAgent |
| **DELETED** | `analytics-store.ts` | — | Fully replaced by `useUsageQuota()` + `usePopularDocuments()` in `use-usage.ts`. Analytics page + `use-analytics.ts` also deleted (Feb 26) |
| **DELETED** | `admin-store.ts` | — | Fully replaced by `useUsersQuery()`, `useOrgsQuery()`, mutation hooks |
| **DELETED** | `intelligence-store.ts` | — | Fully replaced by query + mutation hooks |
| **DELETED** | `connectors-store.ts` | — | Fully replaced by `useConnectorProvidersQuery()`, `useConnectorBrowse()`, mutation hooks |
| **DELETED** | `evaluation-store.ts` | — | Fully replaced by `useEvaluationRuns()` |

### Chat Store (Slimmed — WS + Messages Stay, Server Queries Extracted)

```typescript
// Zustand state (client-only)
currentSessionId: string | null
messages: Message[]              // WS streaming updates these directly
isStreaming: boolean
isLoading: boolean
selectedDocumentIds: string[]    // scope RAG query to specific docs
webSearchEnabled: boolean        // persisted toggle
wsConnected: boolean
streamingMessageId: string | null

// Zustand actions
sendMessage(content, wsSendFn?)  // WS-first, REST fallback
setCurrentSession(sessionId)     // Load session messages
createSession(title)             // POST + invalidateQueries(chat.sessions)
clearCurrentSession()
onWsStart / onWsToken / onWsDone / onWsSources / onWsError  // WS callbacks

// Migrated to TanStack Query:
// - loadSessions() → useChatSessionsQuery()
// - submitFeedback() → useSubmitFeedback() mutation
```

### Key Migration Patterns

**1. Zustand → TanStack Query cache invalidation (non-React context):**
```typescript
// In Zustand store actions that need to invalidate TanStack cache:
import { getQueryClient } from '@/lib/query-client'
import { queryKeys } from '@/lib/query-keys'

createSession: async (title) => {
    const response = await api.post('/chat/sessions', { title })
    getQueryClient().invalidateQueries({ queryKey: queryKeys.chat.sessions() })
    return response.data
}
```

**2. Mutation-to-Zustand bridge (mutations that update Zustand state):**
```typescript
// useSubmitFeedback updates messages in Zustand store from within a TanStack mutation:
export function useSubmitFeedback() {
    return useMutation({
        mutationFn: ({ messageId, rating }) => api.post(`/chat/messages/${messageId}/feedback`, { rating }),
        onSuccess: (_, { messageId, rating }) => {
            useChat.setState(state => ({
                messages: state.messages.map(m =>
                    m.id === messageId ? { ...m, feedbackRating: rating } : m
                )
            }))
        }
    })
}
```

**3. Conditional queries via `enabled`:**
**4. Granular Zustand selectors (chat-orchestration hook):**
```typescript
// Actions: selected individually (stable refs, zero re-renders)
const sendMessage = useChat(s => s.sendMessage)

// Streaming state: grouped with useShallow (re-renders on token arrival only)
const { messages, isStreaming } = useChat(useShallow(s => ({
    messages: s.messages, isStreaming: s.isStreaming
})))

// Sessions: from TanStack Query (auto-fetched, cached)
const { data: sessions = [] } = useChatSessionsQuery()
```

### Documents Store (Slimmed — Client-Only UI State)

```typescript
// Zustand state (client-only)
selectedFolderId: string | null
breadcrumbs: Breadcrumb[]
searchQuery: string
sortBy: SortOption
viewMode: 'list' | 'grid'
uploadQueue: UploadItem[]       // transient progress tracking

// Server data now from TanStack Query:
// const { data: documents = [] } = useDocumentsQuery(selectedFolderId)
// const { data: folderTree = [] } = useFolderTreeQuery()
// const { data: uploadLimits } = useUploadLimitsQuery()
```

**Key patterns**:
- **Folder doc counts**: Computed client-side via `useMemo` in `FolderTree` from TanStack Query `documents` data
- **View toggle**: `DocumentList` accepts `viewMode` prop (`'list'` | `'grid'`). Grid renders responsive card layout, list renders table
- **No useEffect for fetching**: TanStack Query auto-fetches when `selectedFolderId` changes (query key includes it)

### Hooks

| Hook | File | Purpose |
|------|------|---------|
| `useChat` | `stores/chat-store.ts` | WS streaming, messages, client selections |
| `useDocuments` | `stores/documents-store.ts` | Client-only UI state (folder selection, view mode, upload queue) |
| `useChatOrchestration` | `hooks/use-chat-orchestration.ts` | Shared chat logic — WS lifecycle, session routing, message sending, attachments, confidence config fetch. Uses `useChatSessionsQuery()`. Used by both `/chat` and landing page |
| `useChatContext` | `hooks/use-chat-context.ts` | Context-aware placeholder, suggestions, empty state based on doc count/types/auth/filters |
| `useFileAttachment` | `hooks/use-file-attachment.ts` | Inline attachment state (files, URLs, YouTube) |
| `useChatWebSocket` | `hooks/use-chat-websocket.ts` | WebSocket connection + reconnection |
| `useStudioSuggestion` | `hooks/use-studio-suggestion.ts` | Smart Chat→Studio suggestion — dual trigger (strong keyword ≥0.8 immediate, count-based every 4th msg fallback). Classifies CURRENT exchange only |
| `useRotatingPlaceholder` | `hooks/use-rotating-placeholder.ts` | Cycling placeholder text for AI prompt bar (6 prompts, 3.5s interval) |
| `useHotkey` | `hooks/use-hotkey.ts` | Lightweight keyboard shortcut hook (`mod+shift+s`, `mod+enter`, etc.) with platform detection (⌘/Ctrl). `formatShortcut()` for display |
| `useConfetti` | `components/ui/confetti-burst.tsx` | CSS confetti animation hook — `fire()` triggers 25-particle burst in brand colors, auto-cleans after 2s |
| `useCitations` | `components/citations/useCitations.ts` | Citation parsing + display |

#### useChatContext (Context-Aware UI)

Pure `useMemo` hook — computes placeholder text, suggestion pills, empty state copy, and doc count:

```typescript
const { placeholder, suggestions, emptyState, docCount } = useChatContext({
    documents,           // Document[] from store
    selectedDocumentIds, // string[] — active filter
    isEmpty: messages.length === 0,
    isAuthenticated: !!user,
    hasMessages: messages.length > 0,
})
```

- **Placeholder**: Adapts to auth state, doc count (0/1/2-5/6+), active filters, conversation state
- **Suggestions**: `SuggestionAction` discriminated union — `send` (prompt), `upload` (file input), `url` (attachment menu), `library` (doc selector). Multimodal-first: "Upload documents or media", "Transcribe audio or video" pills for zero-doc state
- **Empty state**: Heading + description for onboarding (0 docs, multimodal messaging), KB nudge (1-3 docs: "Upload more files"), standard (4+ docs)
- **docCount**: Exposed for components that need document count awareness
- Used by both `ChatPageContent` and landing page `ChatLanding`

#### useFileAttachment (Inline Attachments)

Reusable hook for managing inline file/URL attachments in any input component:

```typescript
const {
    attachments,          // Attachment[] — current attachments
    addFiles,             // (files: File[]) => void — trigger upload (mutateAsync captures documentId)
    addUrl,               // (url: string) => Promise<void> — ingest URL/YouTube (mutateAsync captures documentId)
    removeAttachment,     // (id: string) => void — remove by ID
    clearAttachments,     // () => void — clear all
    attachedDocumentIds,  // string[] — backend doc IDs for RAG scoping (from both uploads and URLs)
    isUploading,          // boolean — any in uploading state
    hasAttachments,       // boolean
    attachmentCount,      // number
} = useFileAttachment()
```

Delegates to TanStack mutation hooks (`useUploadDocument`, `useIngestUrl`). Both `addFiles` and `addUrl` use `mutateAsync` to capture `documentId` from the backend response and set attachment `status` ('ready' on success, 'error' on failure). Auto-detects YouTube URLs. Brand-colored chips: file=primary, url=lavender, youtube=peach.

**Badge sync (Mar 21)**: The "+" attachment menu badge (`selectedSourceCount` in `use-chat-orchestration.ts`) now uses `new Set([...selectedDocumentIds, ...attachedDocumentIds]).size` to include inline-attached documents in the count, not just library-selected ones. Only completed uploads (with `documentId`) are counted — in-flight uploads are excluded since they aren't queryable yet.

### Pattern: Store Access in Components

```typescript
// Direct hook usage (reactive — re-renders on change)
const { messages, sendMessage, isStreaming } = useChat()

// Non-reactive access (for callbacks, event handlers)
const user = useAuth.getState().user
```

---

## Component Library

### UI Primitives (30+ shadcn/Radix components in `components/ui/`)

| Component | File | Description |
|-----------|------|-------------|
| Button | `button.tsx` | Primary, secondary, destructive, ghost variants |
| Input | `input.tsx` | Text input |
| Textarea | `textarea.tsx` | Multi-line input |
| Card | `card.tsx` | Container with header/content/footer |
| Dialog | `dialog.tsx` | Modal dialog |
| Sheet | `sheet.tsx` | Slide-out panel |
| Tabs | `tabs.tsx` | Tabbed interface |
| Table | `table.tsx` | Data table |
| DropdownMenu | `dropdown-menu.tsx` | Context/action menu |
| Select | `select.tsx` | Dropdown select |
| Checkbox | `checkbox.tsx` | Boolean toggle |
| Switch | `switch.tsx` | Toggle switch |
| Slider | `slider.tsx` | Range slider |
| Progress | `progress.tsx` | Progress bar |
| Badge | `badge.tsx` | Status labels |
| ScrollArea | `scroll-area.tsx` | Custom scrollbar (**caveat:** Radix Viewport `h-full` fails with flex-computed heights — use native `overflow-y-auto` instead when parent height comes from `flex-1`) |
| Popover | `popover.tsx` | Popover container |
| Skeleton | `skeleton.tsx` | Loading placeholder |
| GlassCard | `glass-card.tsx` | Glassmorphism card |
| ThinkingSkeleton | `ThinkingSkeleton.tsx` | AI "thinking" animation |
| CommandPalette | `command-palette.tsx` | Cmd+K command palette (global via TopNav `CommandPaletteTrigger`) |
| ThemeToggle | `ThemeToggle.tsx` | Dark/light mode toggle |
| EmptyStateIllustration | `empty-state-illustration.tsx` | 5 SVG variants (`knowledge-base`, `workflows`, `chat`, `search`, `apps`) using brand colors |
| ConnectorLogo | `connector-logos.tsx` | Official SVG logos for Google Drive, Notion, Slack + HardDrive fallback |
| ConfettiBurst | `confetti-burst.tsx` | CSS-only confetti animation (25 particles, brand colors, auto-cleans 2s). `useConfetti()` hook |
| ShortcutTooltip | `shortcut-tooltip.tsx` | Radix Tooltip wrapper showing keyboard shortcut hint on hover |

### Feature Components

| Area | Key Components | Location |
|------|---------------|----------|
| Chat | MessageBubble (**`React.memo` wrapped** with extracted module-level `markdownComponents` const — FP1 fix Mar 5, prevents full message list re-render on every streaming token; confidence-aware, `hasDocuments` prop, `studioSuggestion` prop), MessageList, **ChatInput** (`variant='chat'` default, `variant='studio'` for Studio — unified input component, replaces old `EnhancedChatInput` + `WorkflowAiBar`), AttachmentMenu (**unified 2-section sheet**: "Add new" — upload/URL/connectors, "Use existing" — library with source counts + web search toggle), AttachmentChips (media type labels: AUDIO/VIDEO), InlineDropzone (glass overlay on drag, accepts audio/video drag-drop), ChatSessionsPanel, NoResultsCard (banner variant: inline bubble header with context-aware copy), SuggestedQuestions, **StudioSuggestionPill** (context-aware Chat→Studio bridge — Sparkles+ArrowRight icon pill, calls `startRun()` + navigates to `/studio`) | `components/chat/` |
| Documents | DocumentList (**list/grid view toggle**, Type column for Audio/Video/Image/etc.), DocumentUpload (multimodal messaging: "Documents, images, audio & video — all automatically transcribed and searchable", **anon block CTA** — unauthenticated users see "Sign up free to upload sources" with Lock icon + Create account/Sign in buttons), FolderTree (**client-side folder counts**), FolderBreadcrumb, MoveToFolderModal, ShareFolderModal | `components/documents/` |
| Citations | CitationTooltip (multi-source hover), ResponseWithCitations (inline name pills — truncated source titles), SourceDetailRow, useCitations | `components/citations/` |
| Studio (Workflows) | WorkflowSelector, WorkflowExecutionPanel, WorkflowInputForm, WorkflowResultCard, WorkflowProgressSteps, WorkflowQuotaDashboard, WorkflowTierGate, **WorkflowSidebar** ("My Creations", server-paginated saved workflows list, `hasMore`/`onLoadMore`/`totalCount` props, `getStepCount()` reads slim `stepCount` with definition fallback, mirrors ChatSessionsPanel), BuilderLanding (hero: "Create with AI", 2-tab layout: Templates \| Tools, uses `ChatInput variant="studio"` from `components/chat/`, **drag-and-drop via `InlineDropzone` + `useFileAttachment`** — dropped files auto-select as workflow sources), **RunPanel** (source selector + execute), **GenerateAndRunResults** (keyboard shortcuts ⌘↵ Run Again, ⌘⇧S Share, "Ask in Chat" cross-link button), **StudioRenameBanner** (one-time info bar, localStorage dismiss), **ResultDisplay** (ConfidenceShield + confetti on export + **completeness banner** — amber ≥70% / blue <70% for quantity shortfall transparency), **ReportStatusBadge** (6 hybrid status+sharing configs), **ConfidenceShield** (2-tier green/gray based on `documentIds`). On-demand definition fetch: clicking a saved workflow calls `getCustomWorkflow(id)` before opening RunPanel. **Visual builder fully removed** (Feb 20). Only NL-LLM generation path remains. **`WorkflowAiBar` deleted** (Feb 28) — consolidated into `ChatInput variant="studio"` | `components/workflows/` |
| Intelligence | ContractAnalyzer, DocumentDiff, DocumentSummarizer, EntityExplorer, PromptManager, ModelConfig | `components/intelligence/` |
| Admin (reused in Settings) | SystemOverview, PeopleManagement, OrganizationSettings (**superuser tier management panel** — tier buttons with pricing, org limits display with quotas grid + features; repriced: Starter $15, Pro $49, Business $199; `useOrgLimitsQuery` + `useChangeTierMutation` hooks; **camelCase keys** — API transformer converts snake_case → camelCase, template uses `orgLimits.quotas.maxDocuments` not `max_documents`), **SuperuserUsers** (cross-org paginated user table with search, toggle active/superuser, delete), **SuperuserOrganizations** (cross-org paginated org table with expandable rows for tier override + quota display), SystemLogs, EvaluationRunsTable | `components/admin/` |
| Settings | ProfileSettings, AppearanceSettings, **UsageSettings** (org-scoped stat cards, tier badge, upgrade CTA, top queried sources), SettingsSidebar (role-based: Account/Workspace/System with Usage, Users, Organizations items). **Apr 3**: ConnectedAppsSettings + "Apps" tab removed (connectors not functional) | `components/settings/` |
| Connectors | ConnectorFilePicker, ConnectorStatusBadge — **dead code as of Apr 3** (removed from all active UI, kept for potential re-enablement) | `components/connectors/` |
| Analytics | **DELETED** (Feb 26) — page, components, hooks all removed. Usage data moved to Settings > Usage tab | — |
| Reports (in Chat) | DocumentSelectorModal | `components/chat/` |

---

## Design System & Theme

### Brand System (Feb 11 Redesign)

**Primary color:** Orange (`#ff6b35` — `hsl(16, 100%, 60%)`)

The brand uses a warm, approachable palette:
- **Orange** `#ff6b35` — Primary action color (buttons, links, accents)
- **Peach** `#ffb088` — Secondary warm tone (gradients, highlights)
- **Lavender** `#c3a6ff` — Accent (document citations, gradients)
- **Ink** `#1a1a2e` — Deep dark tone

### Fonts

- **Body:** Inter (400, 500, 600, 700) via `next/font/google` — clean, professional
- **Display/Logo:** Patrick Hand (400) via `next/font/google` — handwritten wordmark
- **CSS variables:** `--font-inter`, `--font-display` (set via `inter.variable` / `patrickHand.variable` on `<body>`)
- **Tailwind:** `font-sans` → `var(--font-inter)`, `font-display` → `var(--font-display)`
- **Body class:** `<body className={`${inter.variable} ${patrickHand.variable} font-sans`}>` — `font-sans` triggers the CSS variable chain
- **Important:** `next/font` generates hashed font names internally. Never reference `'Inter'` or `'Patrick Hand'` as literal names in CSS. Always use the CSS variables (`var(--font-inter)`, `var(--font-display)`) with literal names only as fallbacks

### Logo System

The `LeepiLogo` component (`components/ui/leepi-logo.tsx`) renders a text wordmark:
- **Nav variant (`variant="nav"`):** "leepi" in Patrick Hand (foreground color) + orange ".ai" inline
- **Hero variant (`variant="hero"`):** "leepi" in solid orange (`text-primary`) + ".ai" superscript upper-right in muted foreground (`text-foreground/70`, 35% font size). No gradient — orange, black, and white only
- **Sizes:** `sm` (text-lg), `md` (text-xl), `lg` (text-5xl)
- **Usage:** Used in TopNav, MobileNav, and auth loading screen. All three import `<LeepiLogo />` — no inline logo markup

### Color System (CSS Variables)

All colors defined in `styles/globals.css` as HSL values, consumed via `hsl(var(--variable))`:

| Token | Light Mode | Dark Mode | Tailwind Class |
|-------|-----------|-----------|----------------|
| `--background` | `#ffffff` | `#09090f` (Raycast cool dark) | `bg-background` |
| `--foreground` | `#030712` | `#fafafa` | `text-foreground` |
| `--card` | `#f9fafb` | `hsl(240 12% 8%)` | `bg-card` |
| `--primary` | `#ff6b35` | `#ff6b35` | `bg-primary` |
| `--secondary` | `#f3f4f6` | `hsl(240 10% 12%)` | `bg-secondary` |
| `--muted` | `#f3f4f6` | `hsl(240 10% 12%)` | `bg-muted` |
| `--destructive` | `#ef4444` | `#ef4444` | `bg-destructive` |
| `--border` | `#e5e7eb` | `hsl(240 10% 14%)` | `border` |
| `--peach` | `#ffb088` | `#ffb088` | `text-peach` |
| `--lavender` | `#c3a6ff` | `#c3a6ff` | `text-lavender` |
| `--ink` | `#1a1a2e` | `#1a1a2e` | `text-ink` |
| `--dark-deeper` | — | `#141414` | (input backgrounds) |
| `--dark-sidebar` | — | `#1a1a1a` | (sidebar backgrounds) |

### Dark Mode: Cool Dark (Raycast Bold)

Dark mode uses a cool dark palette (`#09090f` base, `hsl(240 20% 4%)`) inspired by Raycast:
- **Background:** `#09090f` — cool dark, not warm slate
- **Cards:** `hsl(240 12% 8%)` — subtle elevation with blue tint
- **Borders:** `hsl(240 10% 14%)` — visible but not distracting
- **Secondary/Muted:** `hsl(240 10% 12%)` — recessed feel
- **Marketing text opacity**: 3 levels only — `text-white` (headings), `text-white/45` (body), `text-white/30` (captions)

### Marketing CSS Utilities (`globals.css`)

Six Raycast-style utility classes for marketing pages:
- `.text-gradient-hero` — White-to-orange gradient text for H1 headings
- `.text-gradient-metric` — Orange gradient text for trust metrics
- `.glow-hero` — Radial gradient orange glow behind hero/CTA areas
- `.glass-card` — Glassmorphism card (3% white bg, `backdrop-filter: blur(8px)`, hover border glow)
- `.glass-card-glow` — Top border gradient line on hover (pseudo-element `::before`)
- `.btn-gradient` — Gradient orange button with glow shadow + hover lift

### Agent Colors

| Agent | Color | Tailwind |
|-------|-------|----------|
| Chat | `#0066FF` | `text-chat`, `bg-chat` |
| Finance | `#10B981` | `text-finance`, `bg-finance` |

### Navigation: Hybrid Layout

The app uses a **Top Nav + contextual sidebars** pattern (mobile-first):

| Component | File | Purpose |
|-----------|------|---------|
| `TopNav` | `components/layouts/TopNav.tsx` | Global nav bar — hamburger on mobile, horizontal links on desktop, Cmd+K trigger, avatar dropdown (Settings + Logout) |
| `MobileNav` | `components/layouts/MobileNav.tsx` | Slide-out drawer (mobile only) with nav links + user section |
| `PageShell` | `components/layouts/PageShell.tsx` | Viewport-bounded shell: TopNav + optional sidebar + scrollable main content |
| `PageContainer` | `components/layout/PageContainer.tsx` | Standard page wrapper: `max-w-7xl mx-auto px-4 py-6 md:px-6 md:py-8` |

**Mobile (default):** Hamburger icon + centered wordmark + theme toggle + avatar. No sidebar visible.
**Desktop (lg+):** Left wordmark, horizontal nav links (Sources, Chat, Studio), right: Cmd+K trigger + theme toggle + avatar dropdown (Settings + Logout). "New" badge on Studio link (disappears after first visit, `localStorage: leepi:studio-visited`). Chat page has a sessions sidebar (left).

**Viewport Layout:** PageShell uses `h-dvh overflow-hidden` (dynamic viewport height — accounts for mobile address bar) to create a viewport-bounded layout. Sidebar animation uses CSS `transition-[width,opacity] duration-300 ease-out` (framer-motion removed Feb 24). The main content area uses `flex-1 overflow-y-auto` for internal scrolling. This means pages like Chat scroll their content internally (sidebar + messages) instead of the entire page scrolling vertically. Root `layout.tsx` exports `viewport: { interactiveWidget: 'resizes-content' }` so the browser resizes layout when the virtual keyboard appears (prevents chat input from being hidden on mobile).

**Chat Layout — Flex Chain (IMPORTANT):** The chat page uses a deeply nested flex chain to make the message ScrollArea scroll internally. Every element in the chain must propagate height constraints — if any element breaks the chain, scrolling stops working. The chain: `PageShell main (flex-1)` → `ChatPageContent (h-full overflow-hidden)` → center column `(flex-1 flex-col)` → action bar + filter chip → `InlineDropzone (flex-1 flex flex-col min-h-0)` → inner content `(flex-1 flex-col overflow-hidden)` → messages `(flex-1 overflow-hidden)` → `ScrollArea (h-full)`. Key rules: (1) ChatPageContent must use `h-full` not `calc()` — PageShell already constrains height. (2) InlineDropzone must use `flex-1` not `h-full` — `h-full` in a flex column ignores siblings. (3) InlineDropzone must be `flex flex-col` so its children's `flex-1` works. (4) `min-h-0` on flex items overrides CSS default `min-height:auto` that prevents shrinking. (5) **Radix ScrollArea limitation**: Radix `ScrollArea.Viewport` uses `h-full` internally, which needs a definite CSS height on the parent Root. A flex-computed height from `flex-1` does NOT qualify — use native `overflow-y-auto` instead (e.g., DocumentSelectorModal).

**Container Standard:** All page content uses `max-w-7xl` (1280px) with responsive padding: `px-4 py-6` on mobile, `md:px-6 md:py-8` on desktop. Pages can use `PageContainer` component or inline the classes directly.

All protected pages get the TopNav automatically via `(protected)/layout.tsx` → `<PageShell>`.

### Theme Toggle

- **Provider:** `components/theme-provider.tsx` wraps the app
- **Storage:** `localStorage` key `leepi-ui-theme`
- **Modes:** `dark` (default), `light`, `system`
- **Mechanism:** Adds/removes `dark` class on `<html>` element

### Tailwind v4 Quirk

Tailwind v4 requires the `@config` directive in CSS. In `globals.css`:
```css
@import "tailwindcss";
@config "../../tailwind.config.js";
```

This is different from Tailwind v3 which used `tailwind.config.js` automatically.

### Citation Components

| Component | Style | Description |
|-----------|-------|-------------|
| `CitationTooltip` | Radix hover tooltip | Multi-source tooltip: icon + **cleaned title** (`cleanDocumentTitle()`) + snippet (2-line clamp) + page/domain. `delayDuration={200}` |
| `ResponseWithCitations` | Inline name pills | Parses `[N]` markers → inline pills showing **cleaned + truncated** source title (max 18 chars single, 14 chars grouped). Groups adjacent: `[1][2]` → first title + "+1". Style: `text-[11px] bg-primary/10 rounded px-1.5 py-0.5`. Wraps in `CitationTooltip`. `truncate()` helper for title truncation with ellipsis. `cleanDocumentTitle()` strips hash suffixes, replaces underscores, title-cases |
| `SourceDetailRow` | Source list row | Icon + **cleaned title** + snippet + page/domain. Used in sources popover below messages |
| `useCitations` | Hook | Memoized parsing of `[N]` markers, citation grouping, source index mapping |
| `cleanDocumentTitle()` | Utility (`lib/format-utils.ts`) | Strips trailing hex hash suffixes (8+ chars), replaces underscores/hyphens with spaces (file-stem only), title-cases. E.g., `walnut_guide_5b75b12a` → `Walnut Guide`. Already-clean titles (with spaces) pass through unchanged |

**Sources Footer Deduplication** (Mar 7): `message-bubble.tsx` deduplicates `message.sources` by `documentId` via `useMemo`. Sources without `documentId` (e.g., web results) are treated as unique. Footer shows unique document count ("2 sources" instead of "7 sources" for 7 chunks from 2 docs). Popover lists deduplicated sources only.

### Custom Utilities (globals.css)

| Class | Effect |
|-------|--------|
| `.hover-lift` | translateY(-2px) + shadow on hover |
| `.hover-scale` | scale(1.02) on hover |
| `.glass` | Backdrop blur + translucent background |
| `.gradient-text` | Orange→peach→lavender gradient text (analytics dashboard, Studio hero) |
| `.glow` / `.glow-strong` | Orange glow shadow (`#ff6b35` rgba) |
| `.animate-fade-in-up` | Fade in from below |
| `.animate-shimmer` | Shimmer loading effect |
| `.stagger-1` through `.stagger-8` | Animation delays for lists |

### Studio Rename + Visual Polish (Feb 24)

**"Workflows" → "Studio" rename** — frontend-only, zero backend changes. All API endpoints remain `/api/v1/workflows/*`.

**Route move:**
- `app/(protected)/workflows/` → `app/(protected)/studio/` (page, loading, history, history/[id])
- `/intelligence` page and stale 301 redirects (`/workflows→/studio`, `/intelligence→/studio`) removed (Feb 24)

**Navigation labels:**
- TopNav: `Sources | Chat | Studio` (was `Documents | Chat | Workflows`)
- MobileNav: Same rename + `Sparkles` icon for Studio (was `Workflow` icon)
- Home page sidebar: Same rename
- "New" badge on Studio link: `localStorage('leepi:studio-visited')` — badge shows until first visit to `/studio`

**Internal labels:**
- Hero heading: `"Create with AI"` (was "Build a workflow") — "AI" in gradient `<span>`
- Sidebar heading: `"My Creations"` (was "My Workflows")
- Empty sidebar: `"Nothing saved yet"` (was "No workflows yet")
- Results: `"Generating..."` / `"Running..."` (was "Generating your workflow..." / "Running workflow...")
- All `"Back to Studio"` (was "Back to workflows")
- History empty: `"Run something in Studio to see results here."` (was "Run a workflow...")

**New components:**

| Component | File | Purpose |
|-----------|------|---------|
| `StudioRenameBanner` | `components/workflows/builder/studio-rename-banner.tsx` | One-time info bar: "Workflows is now Studio — same features, clearer name." Dismissed via `localStorage('leepi:studio-banner-dismissed')` |
| "Ask in Chat" button | `components/workflows/builder/generate-and-run-results.tsx` | Cross-link button in results action bar. Navigates to `/chat` + toast |

**Visual polish (5 CSS utility applications):**

| Utility | Where | Effect |
|---------|-------|--------|
| `.gradient-text` | Builder hero heading ("Create with AI") | Orange→peach→lavender gradient text |
| `.glow-strong` | Studio "Generate & Run" button | Orange glow = "AI is working" visual language |
| `font-display` | Chat empty state, builder hero subtitle, sidebar empty state | Patrick Hand font lowers enterprise intimidation |
| `.hover-lift` | Template cards, tool cards in `BuilderLanding` | Pinterest/Notion-style tactile pop on hover |
| `.animate-shimmer` | Sonner toast during `generateAndRun()` | Shimmer bottom border communicates active work |
| `.glass` | `InlineDropzone` drag overlay | Frosted glass effect + larger icon + `font-display` text |

**localStorage keys:**
- `leepi:studio-visited` — "New" badge on nav (set when `pathname.startsWith('/studio')`)
- `leepi:studio-banner-dismissed` — Rename banner (set on dismiss click)

**What stayed unchanged (internal names, no user impact):**
- `components/workflows/` directory name
- `lib/workflow-api.ts` (backend API paths)
- `stores/workflow-builder-store.ts`, `stores/workflow-store.ts`
- `hooks/queries/use-workflows.ts`, `hooks/mutations/use-workflow-mutations.ts`
- All `data-testid` attributes
- All backend files, routes, and database schemas

### Accessibility

- `prefers-reduced-motion: reduce` disables all animations
- All Radix UI components include keyboard navigation and screen reader support
- Custom scrollbar styling for webkit + Firefox
- Touch targets: Minimum 44x44px for all interactive elements (mobile-first)

### Mobile Responsive Conventions (Feb 24)

All pages are mobile-first — default styles target mobile (<640px), breakpoints scale up:

| Pattern | Usage | Example |
|---------|-------|---------|
| **Hide on mobile** | Desktop-only sidebars, icon bars | `hidden md:flex`, `hidden lg:block` |
| **Stack on mobile** | Side-by-side → vertical | `flex flex-col sm:flex-row` |
| **Icon-only buttons** | Hide text labels on mobile | `<span className="hidden sm:inline">Label</span>` |
| **Responsive padding** | Smaller on mobile | `px-3 sm:px-4`, `p-3 pb-4 sm:p-4 sm:pb-6` |
| **Horizontal scroll bars** | Dense toolbars/filters | `overflow-x-auto scrollbar-none shrink-0` |
| **Mobile top bar** | Replace desktop sidebar | `md:hidden flex items-center justify-between h-12 px-3 border-b` |
| **Mobile dropdown** | Collapsible panels (folders) | `AnimatePresence` + `motion.div` with `height: 0 → auto` |
| **Responsive min-width** | Prevent overflow | `min-w-0 sm:min-w-[200px] w-full sm:w-auto` |
| **Use `h-full` not `calc()`** | PageShell provides height | Pages should use `h-full`, not `h-[calc(100vh-56px)]` |
| **`h-dvh` not `h-screen`** | Dynamic viewport height | Accounts for mobile address bar resize |
| **`flex-col md:flex-row`** | Settings/admin layouts | Tab bar stacks above content on mobile, beside on desktop |

**Key files updated (Feb 24):**
- `page.tsx` — Landing: icon sidebar hidden, mobile top bar for auth + unauth views
- `settings/page.tsx` — Tab bar stacks vertically on mobile (`flex-col md:flex-row`)
- `studio/page.tsx` — Uses `h-full` instead of viewport calc
- `ChatPageContent.tsx` — Status bar horizontal scroll, icon-only action buttons
- `documents/page.tsx` — Mobile folder toggle + animated dropdown
- `documents/upload/page.tsx` — Removed duplicate header, compact button text
- `builder-landing.tsx` — Hero + quota stack vertically on mobile
- `workflow-quota-dashboard.tsx` — Responsive min-width
- `ErrorBoundary.tsx` — Added `'use client'` (class component in Server Component tree)

---

## Frontend Security (Mar 5 Audit)

4 frontend security fixes from the Mar 5 full-stack audit:

| ID | Issue | File | Fix |
|----|-------|------|-----|
| **FH1** | Open redirect on login + OAuth callback | `login/page.tsx`, `oauth/callback/page.tsx` | `getSafeRedirect()` validates `?redirect=` param starts with `/` and not `//`. Prevents `?redirect=https://evil.com` |
| **FM2** | Prototype pollution in API transformer | `lib/api-transformer.ts` | `transformResponseKeys()` and `transformRequestKeys()` filter `__proto__`, `constructor`, `prototype` keys. Prevents attacker-crafted API responses from polluting Object prototype |
| **FM3** | Hardcoded Railway URL as WS fallback | `hooks/use-chat-websocket.ts` | Removed hardcoded `api.example.com` fallback from `deriveWsUrl()`. Staging envs were silently sending WS traffic to production |
| **FP1** | MessageBubble missing React.memo | `components/chat/message-bubble.tsx` | Wrapped in `React.memo` with extracted module-level `markdownComponents` const. During streaming (~50 tokens/sec), every token was re-rendering the entire message list. Now only the active bubble re-renders |

**Tests**: `lib/__tests__/api-transformer.test.ts` (3 new FM2 tests).

---

## Key Patterns & Quirks

### 1. Hydration Guard (Zustand Persist)

Both `page.tsx` (root route) and `(protected)/layout.tsx` use Zustand's persist hydration API to avoid rendering before `isAuthenticated` reflects the real localStorage value:

```typescript
const [storeReady, setStoreReady] = useState(
    useAuth.persist?.hasHydrated() ?? false
)
useEffect(() => {
    if (useAuth.persist?.hasHydrated()) {
        setStoreReady(true)
        return
    }
    return useAuth.persist.onFinishHydration(() => setStoreReady(true))
}, [])

if (!storeReady || !isAuthenticated) {
    return <div className="h-dvh bg-background" />
}
```

Without this, `isAuthenticated` is `false` on the first render (Zustand initial state before persist rehydrates from localStorage), causing a flash of the landing page for authenticated users or a false redirect to `/login` on protected routes.

### 2. Vercel Dynamic Route Placeholders

Vercel injects `%%drp:...%%` placeholders in static HTML for dynamic routes during build. The `ChatPageContent` guards against this:

```typescript
const rawSessionId = typeof params.sessionId === 'string' ? params.sessionId : undefined
const sessionId = rawSessionId && !rawSessionId.includes('%') ? rawSessionId : undefined
```

### 3. Citation Rendering

LLM responses include inline citation markers like `[1]`, `[2]`. The `ResponseWithCitations` component:
1. Parses text for `[N]` patterns via `useCitations` hook
2. Renders inline name pills showing truncated source title (`text-[11px] bg-primary/10 rounded px-1.5 py-0.5`)
3. Groups adjacent markers: `[1][2]` → first source title + "+1" pill. Single citations truncated at 9 chars, multi-source at 7 chars
4. Each pill is wrapped in `CitationTooltip` — hover shows full source title, snippet, page/domain

**Citation Consistency (Feb 23):** The backend now guarantees numeric-only citations in `formatted_response`. A 3-layer fix ensures consistent `[N]` format across all RAG strategies (simple, multi-hop, etc.): (1) strengthened prompt instructions with CORRECT/WRONG examples, (2) context builder separates title from `[Source N]` label to reduce LLM temptation, (3) `CitationExtractor._normalize_title_citations()` converts any remaining `[Title]` patterns to `[N]` before numeric extraction. The frontend `useCitations.ts` regex `\[(\d+)\]` works without changes.

Citations come from two paths:
- **REST:** Already camelCase (via axios transformer)
- **WebSocket:** Raw snake_case — needs dual-key handling in `mapCitations()`

### 4. Optimistic Updates (Chat)

When sending a message:
1. User message added to `messages[]` immediately (optimistic)
2. Placeholder assistant message created with empty content
3. WS tokens append to the assistant message's content
4. If REST fallback: full response replaces the placeholder

### 5. Document Scoping

All 4 attachment paths correctly capture document IDs and scope RAG queries (Feb 23 fix):

| Path | How ID is captured | Where stored |
|------|-------------------|--------------|
| Library selector | `DocumentSelectorModal` → `setSelectedDocumentIds` | Chat store |
| File upload | `useFileAttachment.addFiles()` → `mutateAsync` → `.then(doc => documentId)` | Attachment state |
| URL/YouTube | `useFileAttachment.addUrl()` → `mutateAsync` → `documentId` | Attachment state |
| Connector import | `ConnectorFilePicker.onImported(docIds)` → `setSelectedDocumentIds` | Chat store |

- `attachedDocumentIds` auto-merge into `selectedDocumentIds` immediately via `useEffect` in `useChatOrchestration` (no need to wait for send). Send-time merge in `handleSend` remains as safety net
- Sent as `document_ids` in the WS message payload
- Backend WS handler extracts `document_ids` with session-level fallback → passes to `RAGQueryRequest`
- Empty selection → `document_ids=None` → RAG searches everything (correct default)
- **Note:** The Sources sidebar was removed (Feb 14) and its component file deleted (Feb 17 cleanup) — document selection is now exclusively through the "+" attachment menu

**Unified Attachment Sheet (Feb 23):** The "+" `AttachmentMenu` uses a Gemini-style two-section layout:
- **"Add new"** section: Upload files, Paste URL (connector apps removed Apr 3 — not functional)
- **"Use existing"** section: "From your library" (shows `{N} sources available` + `{M} selected` badge), Web search toggle (ON/OFF switch, stays open on click)
- **Filter bar removed** (Feb 27): The "All sources" passive label was deleted. The bar now only appears when there are active contextual actions (sources selected, web search on, or session has messages enabling PDF Report/Share buttons). This gives a cleaner default chat view.
- **Sidebars collapsed by default** (Feb 27): Both Chat History and Studio My Creations sidebars start collapsed (`sidebarCollapsed=true`). Users click the PanelLeft toggle in the action bar to expand. The toggle shows "History {N}" or "My Creations {N}" badge when collapsed.
- Props flow: `useChatOrchestration` → `ChatInput` → `AttachmentMenu` (librarySourceCount, selectedSourceCount, webSearchEnabled, onToggleWebSearch)

### 6. Multimodal UX (Feb 16 Revamp)

The app presents multimodal capabilities (vision captioning, audio transcription, video processing) prominently across the UI:

**Terminology**: "Documents" → "Sources" / "Knowledge Base" throughout the app:
- Documents page title: "Knowledge Base" (with subtitle "documents, images, audio & video")
- Upload button: "Add Sources", upload CTA: "Upload Sources"
- Search: "Search sources..."
- Attachment menu: "Select from your sources"
- Chat suggestions: "Upload documents or media", "Transcribe audio or video"

**Accepted file types**: All ACCEPT_STRING declarations include audio (`.mp3,.wav,.m4a,.ogg,.flac`) and video (`.mp4,.webm,.mov,.avi`) extensions. Three locations must stay in sync:
1. `ChatPageContent.tsx` line 42 — react-dropzone in chat area
2. `attachment-menu.tsx` — "+" menu file input
3. `document-upload.tsx` — `/documents` page dropzone

**Media type indicators**:
- `AttachmentChips`: Shows "AUDIO" / "VIDEO" labels in green/blue for media files
- `DocumentList`: Type column with `getTypeLabel()` — PDF, Image, Audio, Video, Spreadsheet, Slides, Document, Code, Text, Web, File
- `useChatContext`: `getSourceTypeLabel()` detects audio/video file types for context-aware suggestions

**Empty state messaging**: Multimodal-first copy: "Upload documents, images, audio, or video — Leepi transcribes, captions, and makes everything searchable with AI."

**Drop zone overlay**: "Drop files, audio, or video to attach" (InlineDropzone)

### Sources Page — Google Drive Layout (Mar 2)

The Sources page (`documents/page.tsx`) was overhauled to match Google Drive's layout:

**Layout**: Full-width (no `max-w-7xl` constraint). Content area: `px-4 py-3`. Compact toolbar (`h-11`) with inline breadcrumb + search + item count + view toggle + refresh + "+ New" dropdown.

**Inline Folder Cards**: At root level, folders render as a card grid above the file list (`data-testid="inline-folder-cards"`). Cards: folder icon + name + item count. Click navigates into folder. Hidden when inside a folder (`selectedFolderId !== null`).

**"+ New" Dropdown**: Primary button with 4 options: Upload files, Upload URL, New folder, From library.

**Sortable Table Columns**: Clickable headers (Name, Type, Size, Date). Click toggles asc/desc sort. Arrow indicator on active column. Default: Date descending. Implemented via `sortField`/`sortDirection` state + `sortedDocuments` useMemo in `document-list.tsx`.

**Sidebar Categories**: `FolderTree.tsx` now shows 3 categories above the folder list:
- "All Sources" (FileText icon, total doc count) — default active
- "Recent" (Clock icon, docs from last 7 days)
- "All Documents" (FolderIcon, legacy root)
Categories use `activeCategory` state (`'all' | 'recent' | null`).

**Nested Folder Tree**: `FolderNode` recursive component. Depth-based indentation (`paddingLeft: 8 + depth * 16`). Expand/collapse via ChevronRight (rotates 90° when expanded). `expandedFolders` Set state. `childFoldersMap` for tree structure built from `parentId` field.

**Move Document Fix**: `useMoveDocument()` calls `POST /documents/{id}/move?folder_id=X` (was broken: PATCH to legacy M2M endpoint). Supports `folder_id=null` for move to root. Backend bulk-move: `POST /documents/bulk-move`.

### 7. ThinkingSkeleton Behavior

The thinking skeleton (animated dots) shows conditionally:
```typescript
const showSkeleton = isStreaming && (
    !streamingMessageId ||    // REST path (no WS message ID)
    !lastMsg ||               // No messages at all
    (lastMsg.id === streamingMessageId && lastMsg.content === '')  // WS: waiting for first token
)
```
Once the first WS token arrives and content becomes non-empty, the skeleton hides and the message bubble renders progressively.

### 7. Confidence-Aware Rendering

Assistant messages render differently based on a confidence tier:

```
┌─────────────────────────────────────────────┐
│  score < noResultsThreshold (0.3)           │ → "General web answer" banner + LLM answer shown below
│  score >= 0.3 AND < lowThreshold (0.6)      │ → Amber badge + SuggestedQuestions
│  score >= 0.6                               │ → Normal message bubble
└─────────────────────────────────────────────┘
```

**KB Nudge (Feb 16):** The `no_results` tier no longer replaces the answer — it shows a compact amber banner ("General web answer — No matching sources in your knowledge base") ABOVE the LLM's answer. The answer is always visible. Banner includes an "Upload sources for cited answers" CTA button. Uses `NoResultsCard variant="banner"`.

**Empty State KB Nudge:** When users have 1-3 documents, the empty state description says "Upload more sources for better answers with citations" to encourage building their knowledge base. 4+ documents shows the standard description.

**Thresholds** are configurable via backend env vars (`CHAT_CONFIDENCE_NO_RESULTS_THRESHOLD`, `CHAT_CONFIDENCE_LOW_THRESHOLD`) and exposed via `GET /chat/config`. The frontend fetches them once on mount via `fetchConfidenceConfig()` (called inside `useChatOrchestration`), with hardcoded fallback defaults (0.3 / 0.6) if the API is unreachable.

**Hybrid detection:** When `confidenceScore` is available (REST path), thresholds are used directly. When unavailable (WS streaming path — confidence is `None`), falls back to pattern matching on response text + citation count. Both paths now require `sourcesCount === 0` for `no_results` tier (Mar 21 fix — previously only enforced on WS fallback):
- Score < 0.3 AND 0 sources → `no_results`
- Score < 0.6 (or pattern match / 0 sources) → `low`
- Otherwise → `normal`

**Key files:**
- `config/chat-confidence.ts` — `getConfidenceTier()`, `fetchConfidenceConfig()`, `NO_RESULTS_PATTERNS`
- `components/chat/no-results-card.tsx` — Dual variant: `'card'` (legacy full card) and `'banner'` (compact "General web answer" banner above answer, with upload CTA)
- `components/chat/suggested-questions.tsx` — Clickable question pills (up to 3)
- `components/chat/message-bubble.tsx` — Renders confidence tier via `useMemo` + `getConfidenceTier()`. Banner sits above answer bubble (never replaces it)
- `hooks/use-chat-context.ts` — Returns `docCount`; empty state adapts copy for 0 / 1-3 / 4+ documents

### 8. Studio Section Editing (NanoApps CRUD — Mar 25-26)

Studio workflow outputs are now **interactive and editable**. Sections (tables, checklists, etc.) support in-place editing that persists to the backend via `PATCH /api/v1/workflows/executions/{id}/sections/{sectionId}`.

**Architecture**: `SmartCardRenderer` passes `onSectionUpdate` callback to all 15 section components. Components call `onUpdate(sectionId, newData)` → `workflowApi.updateSection()` → backend `PATCH` → SQL UPDATE on `checkpoint_state` or `structured_data` → `flush()` → committed.

**Interactive sections**:
- `checklist-section.tsx`: Click items to toggle passed/failed. 300ms debounce prevents race conditions. Boolean type validation.
- `data-table-section.tsx`: Inline cell editing (click → input → Enter/Escape), add row (+), delete row (trash icon with confirmation), XSS sanitization (strips `<>`), max 500 rows.

**Hardening (Mar 26)**:
- Backend: Execution status check (409 if running), 5MB payload limit, JSON serialization validation, try/commit/rollback
- Frontend: Error toasts on PATCH failure (`toast.error` from sonner), debounce, XSS sanitization, separate `editValue` state for dual-blur fix
- Tests: 14 backend tests, 282 frontend tests

**Key files**: `sections/types.ts` (`OnSectionUpdate`), `smart-card-renderer.tsx` (`onSectionUpdate` prop), `builder/result-display.tsx` (wiring), `workflow-history-detail.tsx` (wiring), `lib/workflow-api.ts` (`updateSection()`).

### 9. Agents (Agent-Service Integration — June 2026)

Studio now has an **Agents tab** that connects to the `agent-service` microservice via the backend proxy (`/api/v1/agents/*`).

**Flow (async polling)**: Builder Landing → Agents tab → click agent card → `startAgent(agent)` → `view: 'agent-input'` → `AgentInputPanel` → `runAgent(slug)` → `POST /api/v1/agents/{slug}/run` returns **202 Accepted** with `execution_id` → frontend polls `GET /api/v1/workflows/executions/{id}` with exponential backoff (`[1s, 1s, 2s, 2s, 3s, 5s]`, max 120 attempts) → on `completed`, extracts sections from `execution.structuredData` → renders via `SmartCardRenderer`. Backward-compat guard: if backend returns sections directly (old 200 response), uses them without polling.

**New files**:
- `lib/agent-api.ts` — `agentApi.list()`, `.get(slug)`, `.run(slug, sources, prompt, options)`
- `builder/source-picker.tsx` — universal multi-source picker (URL/text); chips with remove, max sources enforcement
- `builder/agent-input-panel.tsx` — two-part UI: sources + prompt + dynamic options form (top) + SmartCardRenderer results (bottom)

**Store additions** (`workflow-builder-store.ts`):
- `view: 'agent-input'` — new view type
- `activeAgent`, `agentSources`, `agentPrompt`, `agentOptions`, `agentRunState` — agent run state
- `startAgent(agent)`, `addAgentSource`, `removeAgentSource`, `setAgentPrompt`, `setAgentOption`, `runAgent(slug)` — actions

**AgentRunState** phases: `idle → running → done | error`. Async polling: backend returns 202, `runAgent` polls `workflowApi.getExecution()` until `status=completed` or `failed`. Timeout after ~8min (120 attempts). See [AGENT.md](./AGENT.md) §6 for backend proxy details.

**Types**: `CatalogTab` extended to `'agents' | 'nanoApps' | 'tools'`.

### 10. Session Routing

Chat sessions use URL-based routing:
- New chat: `/chat`
- Existing session: `/chat/sessions/{sessionId}`
- Clicking a session in the sidebar calls `router.push(`/chat/sessions/${sid}`)`
- `ChatPageContent` reads `params.sessionId` and calls `setCurrentSession()`

### 10. Framer Motion + AnimatePresence

Message lists use `AnimatePresence mode="popLayout"` for smooth enter/exit animations. Each message gets spring physics animation:
```typescript
const messageVariants = {
    hidden: { opacity: 0, y: 20, scale: 0.95 },
    visible: { opacity: 1, y: 0, scale: 1, transition: { type: "spring", stiffness: 300, damping: 24 } },
    exit: { opacity: 0, scale: 0.95 },
}
```

**Important:** Do NOT use `initial={{ opacity: 0 }}` on page-level containers — it causes a visible flash (content starts invisible, then pops in). Framer Motion animations should only be used for:
- Message lists (enter/exit transitions)
- MobileNav slide-out drawer
- Decorative elements (tooltips, popovers)
- Landing page sidebar animations

**Removed from (Feb 24 performance optimization):**
- `button.tsx` — `AnimatedButton` was dead code (zero external consumers), pulled framer-motion into shared chunk via 36 importers
- `card.tsx` — `AnimatedCard` was dead code (zero external consumers), pulled framer-motion into shared chunk via 41 importers
- `PageShell.tsx` — Sidebar animation + toggle button hover replaced with CSS `transition-[width,opacity] duration-300 ease-out` and `hover:scale-105 active:scale-95 transition-all`

For page cards and buttons, use the CSS `hover-lift` utility class instead (translateY(-2px) + shadow on hover).

### 11. Code Splitting & Bundle Optimization (Feb 24)

**Bundle analyzer:** `@next/bundle-analyzer` wired in `next.config.ts`. Run `ANALYZE=true npm run build` to generate treemaps at `.next/analyze/client.html`.

**Key findings (pre-optimization):** recharts 1.02 MB (42% of 2.44 MB total), framer-motion 310 KB (duplicated in 3 chunks), @radix-ui 451 KB (expected, well-split).

**Dynamic imports via `next/dynamic`:**
- `smart-card-renderer.tsx`: 5 recharts-heavy sections (`MetricSection`, `ChecklistSection`, `BarChartSection`, `PieChartSection`, `LineChartSection`) loaded on demand with `{ ssr: false }`. 10 lightweight sections remain static imports. **Smart Studio (Mar 2)**: `LAYOUT_CLASSES` maps Design Agent `layout_hint` (full_width/half_width/compact/hero) to CSS. `EMPHASIS_CLASSES` maps `emphasis` (primary/secondary/subtle) to opacity modifiers. Applied per-section via wrapper `<div>`.
- `settings/page.tsx`: 5 admin-only components (`OrganizationSettings`, `PeopleManagement`, `SystemOverview`, `SystemLogs`, `EvaluationRunsTable`) loaded on demand.

**Route loading states:** 5 `loading.tsx` files (server components, CSS-only spinner, zero JS) in `chat/`, `documents/`, `studio/`, `analytics/`, `settings/` — render instantly during route transitions.

**Results:** Settings page 395→189 KB (-52%), auth pages ~-40 KB each, share/workflow detail ~-34 KB each.

**Test pattern for `next/dynamic`:** Tests must mock `next/dynamic` to resolve synchronously. See `smart-card-renderer.test.tsx` for the `vi.mock('next/dynamic', ...)` pattern using `useState`/`useEffect` to re-render when the module resolves, plus `waitFor()` on assertions for dynamically-loaded sections.

---

## Testing

### Unit Tests (Vitest)

```bash
npm test                    # Run all tests
npm run test:watch          # Watch mode
npm run test:coverage       # Coverage report (v8)
```

**Config:** Vitest with jsdom environment, Testing Library for React components.

**Test location:** `src/**/__tests__/*.test.tsx` or colocated `*.test.tsx`

### E2E Tests (Playwright + Allure) — 20 Real User Journeys, 83 Tests, All GREEN

**83 test cases** across 20 journey spec files in `e2e/journeys/`. **All 83 passing** against `leepi.ai` (production). Tests run against the real app (local or production), register a fresh user per suite run, and clean up after themselves. **Hardened Mar 5**: 55 `waitForTimeout` eliminated, 9 `|| true` assertions removed, 11 weak ORs fixed, test tagging + custom fixtures added. **Allure Report Mar 5**: Industry-standard rich reporting with step-level execution, screenshots, network capture, error categories.

```bash
npm run test:e2e                                        # All 20 journeys (local)
npm run test:e2e:prod                                   # All 20 journeys (production)
npm run test:e2e:allure                                 # Run tests + auto-open Allure report
npm run test:e2e:ui                                     # Playwright UI mode
npm run test:e2e:headed                                 # Visible browser
npm run test:e2e:report                                 # View Playwright HTML report
npm run allure:serve                                    # Serve Allure report from allure-results/
npm run allure:generate                                 # Generate static report to allure-report/
npm run allure:open                                     # Open generated Allure report
E2E_ENV=local npx playwright test --grep @smoke         # Smoke subset (~30s)

# Single journey
E2E_ENV=local npx playwright test 08-chat-send-receive
E2E_ENV=local npx playwright test 05-doc-upload-pdf --debug
```

**Architecture:**
- `global-setup.ts` registers a fresh user via `POST /api/v1/auth/register` (email: `e2e-{timestamp}@test.leepi.ai`), writes Allure environment.properties + categories.json
- `auth.setup.ts` performs UI login → saves `storageState.json` (httpOnly cookies + localStorage)
- All 20 journeys use `storageState.json` — already authenticated, no login per test
- `global-teardown.ts` cleans up all test data (documents, sessions, workflows) + auto-generates & opens Allure report (local only, skipped in CI)
- Dual-env via `E2E_ENV` env var (`local` | `prod`)

**Resilience patterns** (hardened Mar 5 — zero-flake overhaul):
- Zero `waitForTimeout` outside genuine debounce — all replaced with `expect(el).toBeVisible()`, `waitForResponse()`, `waitForLoadState()`
- `chat.page.ts` `waitForResponse()` returns `Locator | null` — backend failures don't crash tests
- `chat.page.ts` `sendMessageAndWait()` atomically waits for user + assistant bubble count
- API-driven document uploads via custom `testDocument` fixture (eliminates UI upload flakiness)
- All specs use `data-testid` locators (no fragile class/regex selectors)
- Exponential backoff + jitter in `polling.ts` (1.5× multiplier, 10s cap, 0-500ms jitter)
- `AbortSignal.timeout(30_000)` on all API client fetch calls (was no timeout)
- Journey 18 fully independent — each test creates its own share via API (no shared state)
- `afterAll` cleanup in chat specs (delete sessions via API)

**Test Tags** (for selective CI runs via `--grep`):
- `@smoke`: auth (01-04) + settings (20) — fast CI checks
- `@critical`: upload (05) + chat (08-09) + workflow (14) — core paths
- `@slow`: NL generation (15) + export (17) + sharing (18-19)
- `@chat` / `@documents` / `@workflow`: domain groupings

**Journeys:**

| # | File | Tags | What it tests |
|---|------|------|--------------|
| 1-4 | `01-auth-*` to `04-auth-*` | `@smoke` | Registration, session persistence, Google OAuth, forgot password |
| 5-7 | `05-doc-*` to `07-doc-*` | `@critical @documents` / `@documents` | PDF/multi-format upload, document management (search, filter, delete) |
| 8-13 | `08-chat-*` to `13-chat-*` | `@critical @chat` / `@chat` | Send/receive, WebSocket streaming, attachments, sessions, confidence/feedback, document scoping |
| 14-17 | `14-workflow-*` to `17-workflow-*` | `@critical @workflow` / `@workflow` / `@slow` | Template execution, NL generation, export (PPTX). All navigate to `/studio` |
| 18-19 | `18-sharing-*` to `19-sharing-*` | `@slow @workflow` / `@slow @chat` | Workflow + chat sharing via public token links. History at `/studio/history` |
| 20 | `20-settings-profile` | `@smoke` | Settings navigation, profile display, tab switching |

**Page Objects:** `e2e/pages/` — `login.page.ts`, `chat.page.ts`, `documents.page.ts`, `workflows.page.ts`, `topnav.page.ts`
**Helpers:** `e2e/helpers/` — `api-client.ts` (typed backend API + 30s timeout), `polling.ts` (exponential backoff + jitter), `allure-helpers.ts` (tagJourney, tagSeverity, allureStep)
**Fixtures:** `e2e/fixtures/e2e-fixtures.ts` — custom fixtures: `apiClient` (auto-login), `testDocument` (API upload + auto-cleanup), `testChatSession`, `page` override (network request capture → Allure attachment)

**Allure Reporting** (added Mar 5):
- Reporter: `allure-playwright` with `detail: true`, `suiteTitle: true`
- Screenshots: `'on'` for all tests (captures final state, not just failures)
- Network capture: `page` fixture override captures all `/api/` and `/auth/` requests, attaches timing table + JSON to each test
- Allure annotations: 6 critical specs have `allureStep()` wrappers + key-moment screenshot attachments (after AI response, after document upload, after workflow results, etc.)
- Environment tab: E2E_ENV, frontend/backend URLs, OS, Node version, timestamp
- Categories tab: Timeout, Auth, Network, Assertion failure classification
- Auto-open: Report generates + opens in browser after local test runs (skipped in CI)

**Browsers:** Chromium (Desktop Chrome). CI: 2 retries, `maxFailures: 10`, `smoke` project for fast checks.

### Test File Naming

```
components/chat/__tests__/message-bubble.test.tsx
components/workflows/__tests__/workflow-selector.test.tsx
# research-store tests removed (merged into chat-store)
```

---

## Build & Deployment

### Build

```bash
npm run build   # Runs `next build`
npm start       # Runs `next start` (production server)
```

### TypeScript Check

```bash
npx tsc --noEmit    # Type check without emitting JS
```

This is NOT run during `next build` by default. Run it separately in CI.

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `NEXT_PUBLIC_BACKEND_URL` | No | `https://api.example.com` | Backend origin URL (used for Next.js API proxy rewrite destination + WebSocket direct connection) |
| `NEXT_PUBLIC_NANGO_URL` | No | — | Self-hosted Nango server URL for OAuth popup. Production value: `https://nango.example.com`. Only needed when connectors feature is enabled |

**Two frontend env vars.** All secrets (API keys, DB URLs, etc.) live on the backend. Nango URL is only needed for the Connected Apps feature (Settings > Apps tab).

**Note:** `NEXT_PUBLIC_API_URL` was removed in Feb 2026. It is replaced by `NEXT_PUBLIC_BACKEND_URL`. REST API calls always go to `/api/v1` (same-origin), proxied by Next.js rewrites to `NEXT_PUBLIC_BACKEND_URL`.

### Per-Environment Values

| Environment | `NEXT_PUBLIC_BACKEND_URL` |
|-------------|--------------------------|
| Local dev (Docker backend) | `http://localhost:8001` |
| Local dev (prod backend) | Not set (defaults to production Railway URL) |
| Vercel production | Not set (defaults to production Railway URL) or set explicitly in Vercel Dashboard |
| Vercel preview | Same as production (or override per branch) |

### How the Proxy Works

REST API calls use `baseURL = '/api/v1'` (hardcoded in `api.ts`). Next.js `rewrites()` in `next.config.ts` forwards `/api/v1/:path*` to `${NEXT_PUBLIC_BACKEND_URL}/api/v1/:path*`. This makes all API requests same-origin, so auth cookies are first-party and always sent by the browser. WebSocket connects directly to `NEXT_PUBLIC_BACKEND_URL` (Next.js rewrites don't support WS upgrade).

---

## Docker (Local)

### Running the Backend Locally

```bash
# From project root — builds backend Docker image and runs it on port 8001
docker compose -f docker-compose.prod.yml up --build

# In another terminal — run the frontend
cd frontend
NEXT_PUBLIC_BACKEND_URL=http://localhost:8001 npm run dev
```

The Docker backend connects to **production databases** (Railway PostgreSQL, Qdrant Cloud, Redis) but runs the server locally. This is useful for testing backend changes before deploying.

### CORS

The backend uses `settings.effective_cors_origins` — production-only origins by default, with dev origins merged only in non-production:
- **Production**: `https://leepi.ai`
- **Development** (additional): `http://localhost:5173`, `http://localhost:3000`, `http://127.0.0.1:5173`, `http://127.0.0.1:3000`

**Note**: `localhost` origins are NOT available in production. If you get CORS errors in prod, add your origin to `cors_origins` in Railway env vars.

### WebSocket in Docker

WebSocket connects directly to `ws://localhost:8001/api/v1/chat/ws/{clientId}` (not through the Next.js proxy). When `NEXT_PUBLIC_BACKEND_URL=http://localhost:8001` is set, the `deriveWsUrl()` function in `use-chat-websocket.ts` handles the `http://` → `ws://` conversion automatically.

---

## Railway (Production Backend)

### URL

`https://api.example.com`

### Railway Architecture (4 Services, 2 Volumes)

**Plan**: Pro ($20/mo + usage, 50 GB volume limit)

| Service | Type | Purpose |
|---------|------|---------|
| **llm** | Docker (backend) | FastAPI app — auto-deploys from `main` branch |
| **Postgres** | Managed database | Shared: `railway` database (~75 MB, app tables + Alembic) + `nango` database (~29 MB, OAuth tokens, AES-GCM encrypted) |
| **Redis** | Managed cache | Shared: app cache (quota, rate limiting, sessions) + Nango caching |
| **nango-server** | Docker (`nangohq/nango-server:hosted`) | Self-hosted Nango OAuth infrastructure — handles OAuth popup, token storage/refresh, API proxying for Google Drive, Notion, Slack |

**Volume usage** (postgres-volume, 500 MB max):
- ~280 MB total used: ~104 MB DB data + 80 MB WAL logs (Postgres minimum) + ~117 MB ext4 filesystem overhead
- `document_chunks` is the largest table (~55% of DB) — grows with document uploads
- Soft-deleted documents leave orphan chunks — run `python backend/scripts/purge_deleted_documents.py` periodically to reclaim space
- `VACUUM FULL` physically compacts tables (locks 5-10s) — regular `VACUUM` (automatic) marks space reusable without locking

**Nango server env vars** (set in Railway nango-server service):
- `NANGO_DB_HOST`, `NANGO_DB_PORT`, `NANGO_DB_USER`, `NANGO_DB_PASSWORD` → shared Postgres
- `NANGO_DB_NAME=nango` (separate database from app)
- `NANGO_REDIS_URL` → shared Redis
- `NANGO_SECRET_KEY` → API authentication
- `NANGO_SERVER_URL=https://nango.example.com`
- `FLAG_SERVE_CONNECT_UI=true`

**Backend connector env vars** (set in llm service):
- `ENABLE_CONNECTORS=true`
- `ENABLE_GOOGLE_DRIVE_CONNECTOR=true`, `ENABLE_NOTION_CONNECTOR=true`, `ENABLE_SLACK_CONNECTOR=true`
- `NANGO_SECRET_KEY` → same as nango-server
- `NANGO_BASE_URL=https://nango.example.com`

### Deployment

- **Trigger:** `git push origin main` (auto-deploy)
- **Dockerfile:** `backend/Dockerfile`
- **Health check:** `GET /health` every 10s
- **WebSocket support:** Yes (Railway supports WS natively)

### Key Endpoints Used by Frontend

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/v1/auth/login` | POST | Login (sets httpOnly cookies) |
| `/api/v1/auth/me` | GET | Get current user |
| `/api/v1/auth/logout` | POST | Logout (clears cookies) |
| `/api/v1/chat/config` | GET | Chat UI config (confidence thresholds, no auth) |
| `/api/v1/chat/sessions` | GET/POST | List/create chat sessions |
| `/api/v1/chat/sessions/{id}/messages` | GET/POST | Get/send messages |
| `/api/v1/chat/messages/{id}/feedback` | POST | Submit feedback (1/-1) |
| `/api/v1/chat/ws/{clientId}` | WS | Real-time chat streaming |
| `/api/v1/documents/` | GET/POST | List/upload documents |
| `/api/v1/documents/{id}` | GET/PATCH/DELETE | Document CRUD |
| `/api/v1/documents/{id}/chunks` | GET | Document chunks |
| `/api/v1/documents/collections` | GET/POST | Folder management |
| `/api/v1/chat/sessions/{id}/report/generate` | POST | Generate PDF report from chat session |
| `/api/v1/chat/sessions/{id}/report/download` | GET | Download generated PDF |
| `/api/v1/chat/reports/report-limits` | GET | Tier-based report generation limits |
| `/api/v1/chat/sessions/{id}/charts/request` | POST | Render chart from data |
| `/api/v1/intelligence/summarize` | POST | Summarize document |
| `/api/v1/intelligence/analyze-contract` | POST | Contract analysis |
| `/api/v1/intelligence/extract-entities` | POST | Entity extraction |
| `/api/v1/intelligence/classify` | POST | Document classification |
| `/api/v1/intelligence/extract-form-fields` | POST | Form field extraction |
| `/api/v1/intelligence/diff` | POST | Document comparison |
| `/api/v1/workflows/` | GET | List workflows |
| `/api/v1/workflows/execute` | POST | Execute workflow |
| `/api/v1/workflows/executions` | GET | Execution history |
| `/api/v1/workflows/executions/{id}` | GET | Execution detail |
| `/api/v1/workflows/quota` | GET | Quota usage |
| `/api/v1/workflows/custom` | POST/GET | Create/list custom workflows (generate-and-run auto-saves here) |
| `/api/v1/workflows/custom/{id}` | GET/DELETE | Get or delete custom workflow (`PATCH` update + `POST /validate` removed — were canvas-only) |
| `/api/v1/workflows/generate` | POST | Generate workflow definition from natural language prompt |
| `/api/v1/workflows/generate-and-run` | POST | Generate + auto-save + execute in one call (202 ACCEPTED) |
| `/api/v1/workflows/executions/{id}/export/pptx` | GET | Download execution result as PPTX (blob download via `exportPptx()`) |
| `/api/v1/workflows/executions/{id}/export/pdf` | GET | Download execution result as PDF (blob download via `exportPdf()`) |
| `/api/v1/workflows/executions/{id}/export/csv` | GET | Download execution result as CSV (blob download via `exportCsv()`) |
| `/api/v1/workflows/executions/{id}/share` | POST | Create shareable link for execution result (returns `ShareResponse` with token + URL) |
| `/api/v1/workflows/executions/{id}/share` | DELETE | Revoke shareable link (204 No Content) |
| `/api/v1/workflows/executions/share-statuses` | GET | Batch share status for multiple execution IDs (query param `ids=...`) |
| `/api/v1/workflows/shared/{token}` | GET | Public — view shared workflow result (no auth, token IS auth). Returns `SharedExecutionResponse` |
| `/api/v1/workflows/shared/{token}/export/pdf` | GET | Public — download shared result as PDF (no auth) |
| `/api/v1/workflows/shared/{token}/export/csv` | GET | Public — download shared result as CSV (no auth) |
| `/api/v1/workflows/shared/{token}/export/pptx` | GET | Public — download shared result as PPTX (no auth) |
| `/api/v1/chat/sessions/{id}/share` | POST | Create shareable link for chat session (returns `ChatShareResponse` with token + URL) |
| `/api/v1/chat/sessions/{id}/share` | DELETE | Revoke chat share link (204 No Content) |
| `/api/v1/chat/shared/{token}` | GET | Public — view shared chat session (no auth). Returns `SharedChatSessionResponse` with messages + citations |
| `/api/v1/connectors/providers` | GET | List available connector providers + connection status |
| `/api/v1/connectors/{provider}/connected` | POST | Save org↔Nango mapping after OAuth (admin only) |
| `/api/v1/connectors/accounts` | GET | List org's connected accounts |
| `/api/v1/connectors/accounts/{provider}` | DELETE | Disconnect provider (admin only) |
| `/api/v1/connectors/{provider}/browse` | GET | Browse files/pages/channels via Nango proxy |
| `/api/v1/connectors/{provider}/import` | POST | Import items → create Documents → bg processing |
| `/api/v1/connectors/quota` | GET | Connector quota usage per tier |
| `/api/v1/connectors/{provider}/send` | POST | Send message via provider (Slack only) |
| `/api/v1/admin/metrics` | GET | Admin metrics |

### Nango OAuth Workflow (Connected Apps)

The frontend uses the `@nangohq/frontend` SDK to initiate OAuth with third-party providers. Nango is self-hosted on Railway at `https://nango.example.com`.

**Connect flow:**
```
1. Admin clicks "Connect" on Settings > Apps tab
2. Frontend calls nango.auth(provider, `org-${orgId}`)
   → Nango opens OAuth popup to provider (Google/Notion/Slack)
   → User consents → provider redirects to Nango callback
   → Nango exchanges code for tokens, stores AES-GCM encrypted in shared Postgres (`nango` database)
   → Popup closes, returns to frontend
3. Frontend calls POST /connectors/{provider}/connected
   → Backend saves org ↔ Nango mapping in `connected_accounts` table (NO tokens — Nango stores them)
4. Provider card shows "Connected ✓" with Browse/Disconnect buttons
```

**Browse/Import flow:**
```
1. User clicks "Google Drive" in chat "+" menu (or "Browse" in Settings > Apps)
2. Frontend opens ConnectorFilePicker modal
3. ConnectorFilePicker calls GET /connectors/{provider}/browse?path=/
   → Backend calls Nango Proxy API with Connection-Id + Provider-Config-Key headers
   → Nango decrypts token, auto-refreshes if expired (15-min buffer), proxies to provider API
   → Returns file/page/channel list
4. User selects items, clicks "Import"
5. Frontend calls POST /connectors/{provider}/import with selected item IDs
   → Backend fetches content via Nango proxy → saves to R2 → creates Document records → background processing (extraction → chunking → embedding → Qdrant)
6. Imported documents appear in Knowledge Base, searchable via RAG
```

**Disconnect flow:**
```
1. Admin clicks "Disconnect" on provider card
2. Frontend calls DELETE /connectors/accounts/{provider}
   → Backend soft-deletes ConnectedAccount + calls Nango API to delete connection (revokes tokens)
3. Provider card reverts to "Connect →" state
```

**Tier gating:** Free=0 accounts, Starter=1 account/50 imports per month, Pro=3/500, Business=unlimited. `ConnectorQuotaManager` (Redis, monthly TTL, fail-open). RBAC: connect/disconnect requires admin/owner role; browse/import available to all org members.
| `/api/v1/analytics/usage/summary` | GET | Usage analytics |

---

## Vercel (Production Frontend)

### URL

`https://leepi.ai`

### Deployment

- **Trigger:** `git push origin main` (auto-deploy)
- **Root Directory:** `frontend` (set in Vercel Dashboard → Settings → Root Directory)
- **Build Command:** `npm run build` (automatic)
- **Output:** `.next/` directory (Next.js)
- **Node Version:** 22.x

### Environment Variables (Vercel Dashboard)

| Variable | Value |
|----------|-------|
| `NEXT_PUBLIC_BACKEND_URL` | `https://api.example.com` (optional — this is the default if not set) |
| `NEXT_PUBLIC_NANGO_URL` | `https://nango.example.com` (Nango OAuth server for Connected Apps feature) |

**Note:** `NEXT_PUBLIC_API_URL` was removed. The REST API base URL is now hardcoded to `/api/v1` (same-origin), proxied to the backend via Next.js rewrites in `next.config.ts`.

### Build Skipping (`vercel.json`)

`frontend/vercel.json` defines an `ignoreCommand` that skips builds when only backend files changed:

```json
{ "ignoreCommand": "git diff HEAD^ HEAD --quiet -- ." }
```

Vercel runs this from the project root directory (`frontend/`). `git diff --quiet` exits 0 (no diff) → build skipped. Only commits touching `frontend/` trigger a rebuild. This significantly reduces Vercel build minutes.

### Preview Deployments

Every push to a non-main branch creates a preview deployment at `*.vercel.app`. These use the same env vars as production unless overridden. API calls are proxied through the preview domain (same-origin cookies work automatically).

---

## Mobile & PWA

> **Added March 27, 2026** — Full mobile UX overhaul: responsive design, PWA infrastructure, app-like interactions.

### PWA Infrastructure

The app is installable as a PWA on iOS and Android:

| Feature | Implementation |
|---------|---------------|
| Manifest | `src/app/manifest.ts` — standalone display, maskable icon, portrait orientation |
| Service Worker | `src/app/sw.ts` via `@serwist/next` — CacheFirst for assets, NetworkFirst for API |
| Registration | `components/pwa/sw-register.tsx` — registers SW in production only |
| iOS Meta | `apple-mobile-web-app-capable`, `black-translucent` status bar, apple-touch-icon (180x180) |
| Safe Areas | `viewport-fit: cover` + `pt-[env(safe-area-inset-top)]` on TopNav, `pb-[env(safe-area-inset-bottom)]` on BottomTabBar, `pb-[calc(3rem+env(safe-area-inset-bottom,0px))]` on PageShell `<main>` (dynamic bottom clearance for tab bar + safe area) |
| Config | `next.config.ts` wrapped with `withSerwist()`, disabled in development |

### Responsive Design System

All responsive changes use standard Tailwind breakpoints — no mobile-specific components:

| Breakpoint | Width | Usage |
|------------|-------|-------|
| (default) | 0-639px | Phone layout — compact chrome, wider bubbles, card layouts |
| `sm:` | 640px+ | Tablet — table views visible, 2-col grids, expanded padding |
| `md:` | 768px+ | Desktop nav appears, BottomTabBar hides, TopNav full height |
| `lg:` | 1024px+ | Sidebar panels, 3-4 col grids |
| `min-[400px]:` | 400px+ | BottomTabBar labels visible, document grid 2-col |

**Key responsive patterns:**
- **TopNav:** `h-12 md:h-16` (48px on phones, 64px on desktop)
- **BottomTabBar:** `h-12`, icon-only below 400px, labels above
- **MobileNav drawer:** `w-[85vw] max-w-72` (proportional to screen width)
- **Chat bubbles:** `max-w-[88%] sm:max-w-[80%]` (wider on small screens)
- **Chat avatars:** `w-6 h-6 sm:w-8 sm:h-8` (smaller on phones)
- **Chat input:** `text-base md:text-sm` (16px on mobile prevents iOS auto-zoom)
- **Studio NanoApps:** `grid-cols-2 gap-1.5 sm:grid-cols-3 sm:gap-2 lg:grid-cols-4`
- **Documents table:** Hidden below `sm:`, replaced with card list
- **Marketing sections:** 3-breakpoint padding: `py-12 sm:py-20 lg:py-28`
- **All CTA buttons:** `min-h-[44px]` touch targets
- **Auth buttons:** `min-h-[48px]`

### App-Like Interactions

| Feature | Implementation |
|---------|---------------|
| Tap feedback | `active:scale-[0.98]` on all Button variants (CVA base), `active:scale-95` on BottomTabBar tabs |
| Tab indicator | Framer Motion `layoutId="tab-indicator"` — sliding orange highlight in BottomTabBar |
| Page transitions | `PageTransition.tsx` wrapping PageShell children — `AnimatePresence` with fade+slide (150ms) |
| Overscroll | `overscroll-behavior-y: contain` on scroll containers — prevents accidental browser back |
| Touch utility | `.touch-feedback` CSS class in `globals.css` — `active { transform: scale(0.97) }` |

### Loading Skeletons

All protected pages have layout-matching loading skeletons (not spinners):
- **Chat:** Action bar + alternating message bubbles + input bar
- **Documents:** Toolbar + responsive card grid
- **Studio:** Hero + NanoApp grid (2x4)
- **Settings:** Tab bar + form fields

### Shadow System (Dark Mode)

Tailwind `boxShadow` maps to CSS custom properties in `tailwind.config.js`:
```js
boxShadow: {
    sm: 'var(--shadow-sm)',    // Light: subtle, Dark: deeper
    md: 'var(--shadow-md)',
    lg: 'var(--shadow-lg)',
    glow: 'var(--shadow-glow)', // Orange branded glow
}
```
Dark mode shadows are defined in `globals.css` `.dark` block with higher opacity values.

---

## Troubleshooting

### "Please log in to access this page" on every page load

**Cause:** `auth-storage` in localStorage is missing or corrupted.
**Fix:** Clear localStorage, log in again.

### CORS errors in browser console

**Cause:** Frontend origin not in backend CORS allowlist. In production, only `leepi.ai` and Vercel preview domains are allowed — `localhost` origins are excluded.
**Fix:** Add the origin to `CORS_ORIGINS` in Railway env vars. For local dev, ensure `ENVIRONMENT` is NOT set to `production` (dev origins are auto-merged).

### API calls return `org_id` instead of `orgId`

**Cause:** Interceptor not running (custom axios instance without `ApiClient`).
**Fix:** Always use `import api from '@/lib/api'`, never `axios.create()` directly.

### WebSocket shows "Connection closed (4001)"

**Cause:** JWT cookie missing or expired on WS upgrade.
**Fix:** Re-login. Ensure `withCredentials: true` is set. Check `SameSite=None; Secure` on cookies for cross-origin.

### WebSocket returns 403 Forbidden on handshake

**Cause (fixed Feb 17):** A backend `Depends()` function had `**kwargs` in its signature. FastAPI treats `**kwargs` as a required query parameter for WebSocket endpoints. Since WS clients don't send `?kwargs=...`, FastAPI rejects the connection with close code 1008 → uvicorn translates to HTTP 403.
**Fix:** Backend uses a `_get_ws_llm_provider()` wrapper without `**kwargs`. If this recurs, check all `Depends()` functions on the WS endpoint for `**kwargs` params.

### WebSocket messages show snake_case fields

**Expected.** WS messages bypass axios interceptors. Use dual-key access patterns:
```typescript
const title = data.document_title || data.documentTitle || 'Unknown'
```

### ThinkingSkeleton never disappears

**Cause:** WS `start` event fired but `token` events never arrive (backend error).
**Fix:** Check backend logs. The REST fallback should still work — check `isStreaming` state.

### Documents upload returns 307

**Cause:** Missing trailing slash. `POST /documents` redirects to `POST /documents/`.
**Fix:** Already handled by `ApiClient.handleTrailingSlash()`. If you're using a custom endpoint, add it to `trailingSlashEndpoints`.

### Build fails with "Type error"

```bash
npx tsc --noEmit    # Check exact error
```
Common causes: unused imports (strict mode), missing type annotations, stale `.next/types`.

### Vercel build fails but local build works

**Cause:** Vercel uses Node 22.x. Check for Node version-specific APIs. Also check that env vars are set in Vercel Dashboard.

---

## Git Workflow

```bash
# Development
git checkout -b feature/my-feature
cd frontend && npm run dev       # local dev
npx tsc --noEmit                 # type check
npm test                         # unit tests
git add -A && git commit

# Deploy
git checkout main
git merge feature/my-feature
git push origin main
# → Vercel auto-deploys frontend
# → Railway auto-deploys backend
```

---

## Key Type Definitions

### Message (`types/chat.ts`)

```typescript
interface Message {
    id: string
    role: 'user' | 'assistant' | 'system'
    content: string
    createdAt?: string
    sources?: SourceAttribution[]
    confidenceScore?: number
    tokensUsed?: number
    suggestedQuestions?: string[]
    feedbackRating?: number | null
    metadataJson?: {
        model?: string
        latencyMs?: number
        strategy?: string
        hasWebResults?: boolean
    }
}
```

### SourceAttribution (`types/citations.ts`)

```typescript
interface SourceAttribution {
    type: 'document' | 'web'
    title: string
    url?: string
    snippet?: string
    documentId?: string
    pageNumber?: number
    relevanceScore?: number  // exists in type but hidden from UI (Feb 16)
}
```

### Session (`types/chat.ts`)

```typescript
interface Session {
    id: string
    title: string
    createdAt: string
    updatedAt: string
}
```

---

## File Counts (Current — Post SEO Phase 2)

| Category | Count |
|----------|-------|
| Pages (routes) | 33 (Quick Tools SEO pages removed) |
| Components | 115+ |
| Stores (Zustand, client-only) | 5 (was 9 — 5 deleted, 4 slimmed) |
| Query hooks (`hooks/queries/`) | 8 |
| Mutation hooks (`hooks/mutations/`) | 6 |
| Custom hooks | 5 |
| TanStack infra (`query-client.ts`, `query-keys.ts`) | 2 |
| Config files | 1 |
| Type files | 4 |
| Utility files | 6 |
| Test files | 101 |
| Total `src/` files | ~250 |

## SEO & Marketing Pages

### Marketing Pages (Server Components, zero client JS)
- **Features**: `/features` overview + 6 detail pages (`/features/{slug}`) — detail pages use `FeatureDetailLayout` template (~40 lines each)
- **Tools**: `/tools` overview + 3 detail pages (`/tools/pdf-to-text`, `/tools/image-to-text`, `/tools/audio-to-text`) — SEO landing pages. Data from `data/tools.ts`
- **Use Cases**: `/use-cases` overview + 5 detail pages (`/use-cases/{slug}`) — detail pages use `UseCaseDetailLayout` template (~40 lines each)

### Shared Marketing Components (`components/marketing/`)
| Component | File | Purpose |
|-----------|------|---------|
| `MK` | `styles.ts` | Design token constants (typography scale, spacing, container widths) |
| `PageHero` | `page-hero.tsx` | Gradient text hero with optional breadcrumbs + dual CTAs |
| `Section` | `section.tsx` | Consistent section wrapper (`py-20 sm:py-28`, `max-w-5xl`, optional title) |
| `CtaSection` | `cta-section.tsx` | Glass-card CTA box with glow-hero radial gradient + btn-gradient button |
| `FeatureDetailLayout` | `feature-detail-layout.tsx` | Template for 6 feature detail pages (hero → highlights grid → FAQ → CTA) |
| `UseCaseDetailLayout` | `use-case-detail-layout.tsx` | Template for 5 use-case detail pages (hero → capabilities → templates → FAQ → CTA) |
| `FadeIn` / `StaggerContainer` / `StaggerItem` | `fade-in.tsx` | Scroll-triggered entrance animations (framer-motion `useInView`) |
| `MarketingNav` | `marketing-nav.tsx` | h-16 nav with gradient CTA, `text-[13px]` links |
| `Footer` | `footer.tsx` | 2-column footer (Product, Platform) with logo + support email |

### SEO Infrastructure
- **Sitemap**: 23 URLs in `sitemap.ts` (was 19 — added `/tools` + 3 tool detail pages)
- **Robots**: AI crawler governance in `robots.ts` (GPTBot/PerplexityBot allowed, CCBot blocked)
- **Structured Data**: `<JsonLd>` Server Component (`components/seo/json-ld.tsx`). Organization + SoftwareApplication in root layout. BreadcrumbList on 13 pages. FAQPage on features/use-case pages
- **Dynamic OG Images**: `opengraph-image.tsx` (root + 2 share page types)
- **Favicons**: Edge-generated via `icon.tsx` (32×32) + `apple-icon.tsx` (180×180). Design: orange "L" (Patrick Hand font, fetched from Google Fonts at render) + white ".ai" on dark `#1a1a2e`. PWA icons: `icon-192.png`, `icon-512.png` (static, same design)
- **Data Files**: `data/features.ts` (6 features, `isNew` badge support), `data/use-cases.ts` (5 use cases with Lucide icons)

### Analytics & Tracking
- **PostHog**: Client-side event tracking via `posthog-js`. `person_profiles: 'identified_only'`. Env var: `NEXT_PUBLIC_POSTHOG_KEY` (no-op when unset)
- **Google Analytics 4**: Conditional `<script>` tags in `layout.tsx`. Env var: `NEXT_PUBLIC_GA4_ID` (no-op when unset)
- **Dual-send**: `trackEvent()` in `lib/analytics.ts` sends to both PostHog `capture()` and GA4 `window.gtag?.()`
- **22 tracked events** (16 new, 6 existing — Mar 21):
  - **Auth**: `signup_completed` (register), `login_completed` (login), `identify` (login), `reset` (logout)
  - **Chat**: `chat_session_created`, `chat_message_sent`, `chat_response_received` (WS streaming done), `chat_feedback_submitted` (thumbs up/down)
  - **Documents**: `document_uploaded`, `document_url_ingested`, `document_deleted`, `collection_created`, `search_performed` (debounced client-side filter)
  - **Studio**: `studio_template_selected`, `studio_suggestion_clicked` (Chat→Studio bridge), `workflow_started` (enhanced with templateName/category), `workflow_completed`
  - **Monetization**: `tier_limit_hit` (document upload + URL ingestion)
  - **Growth**: `export_downloaded`, `connector_linked`, `settings_changed`, `share_link_created` (chat + workflow)
- **Watermarks**: "Generated with leepi.ai" on all export surfaces (PDF templates, PPTX slides, CSV footer). "Powered by leepi.ai" on public share pages (`/share/[token]`, `/share/chat/[token]`)

### Error Tracking (Sentry)
- **Frontend**: `@sentry/browser` (~30KB) initialized in `providers.tsx` via `lib/sentry.ts`. Conditional on `NEXT_PUBLIC_SENTRY_DSN` (no-op when unset). `tracesSampleRate: 0.1`, `replaysOnErrorSampleRate: 1.0`. User context set on login (`setSentryUser`), cleared on logout (`clearSentryUser`). `captureException` wired into `ErrorBoundary.tsx` and `global-error.tsx`
- **Backend**: `sentry-sdk[fastapi]` initialized in `main.py` (conditional on `sentry_dsn` setting). Dynamic sampling: health 0%, chat 5%, workflows 50%, default 10%. Filters out 401/403/404/422. `FastApiIntegration` + `SqlalchemyIntegration`
- **Celery worker**: Sentry initialized in `signals.py` `on_worker_ready` with `CeleryIntegration`. `server_name: celery-worker-{hostname}`
- **Reranker worker**: Sentry initialized in `reranker_service/app.py` with `FastApiIntegration`. `server_name: reranker-worker`
- **All services**: `send_default_pii=False`, `traces_sample_rate=0.1`. Graceful degradation via `try/except ImportError`
