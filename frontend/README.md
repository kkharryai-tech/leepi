# Leepi.ai Frontend

A modern React + TypeScript frontend for the Leepi.ai RAG SaaS platform. Perplexity-style standalone page layout with Next.js 15 App Router.

**Production URL**: https://leepi.ai
**Deployment**: Vercel (auto-deploy from GitHub, root directory: `frontend`)

## Recent Changes

---

## Tech Stack

| Technology | Version | Purpose |
|------------|---------|---------|
| Next.js | 15.5.12 | Framework (App Router, Turbopack dev) |
| React | 19.2 | UI framework |
| TypeScript | 5.9.3 | Type safety |
| Tailwind CSS | 4.1.18 | Styling (v4 with `@config` bridge to JS config) |
| TanStack Query | 5.90 | Server state management (queries + mutations) |
| Zustand | 5.0.9 | Client-only state management |
| Axios | 1.13.2 | HTTP client with interceptors |
| shadcn/ui + Radix | - | UI component primitives |
| Recharts | 3.6 | Data visualization |
| Framer Motion | 12.27 | Animations |
| React Hook Form + Zod | 7.71 / 4.3 | Form handling + validation |
| PostHog | 1.359 | Product analytics (+ GA4 dual-send) |
| Vitest | 4.0.16 | Unit/integration testing |
| Playwright | 1.57 | E2E testing |
| Lucide React | 0.562 | Icons |
| Sonner | 2.0.7 | Toast notifications |
| Inter + Patrick Hand | - | Google Fonts (body + display) |

## Project Structure

```
frontend/
├── src/
│   ├── app/                          # Next.js 15 App Router
│   │   ├── (auth)/                   # Route group: login, register
│   │   │   ├── login/page.tsx
│   │   │   ├── register/page.tsx
│   │   │   └── layout.tsx
│   │   ├── (protected)/              # Route group: authenticated pages
│   │   │   ├── admin/page.tsx
│   │   │   ├── analytics/page.tsx
│   │   │   ├── chat/
│   │   │   │   ├── page.tsx
│   │   │   │   ├── sessions/[sessionId]/page.tsx
│   │   │   │   └── _components/ChatPageContent.tsx
│   │   │   ├── documents/
│   │   │   │   ├── page.tsx
│   │   │   │   └── upload/page.tsx
│   │   │   ├── research/
│   │   │   │   ├── page.tsx
│   │   │   │   ├── sessions/[sessionId]/page.tsx
│   │   │   │   └── _components/ResearchPageContent.tsx
│   │   │   ├── settings/page.tsx
│   │   │   └── layout.tsx            # Auth guard wrapper
│   │   ├── layout.tsx                # Root layout (Inter + Patrick Hand fonts, metadata, providers)
│   │   ├── page.tsx                  # Home page
│   │   ├── loading.tsx               # Global loading skeleton
│   │   ├── not-found.tsx             # 404 page
│   │   ├── providers.tsx             # Client context providers
│   │   ├── manifest.ts              # PWA manifest
│   │   ├── robots.ts                # SEO robots.txt
│   │   ├── sitemap.ts               # XML sitemap
│   │   └── opengraph-image.tsx       # OG image generator
│   │
│   ├── components/
│   │   ├── admin/              # Admin panel (system overview, logs, users, billing, evaluation)
│   │   ├── chat/               # Chat input, message bubbles, message list, session panel
│   │   ├── citations/          # CitationTooltip, ResponseWithCitations, SourceDetailRow, useCitations
│   │   ├── connectors/         # OAuth connector status
│   │   ├── documents/          # Document list, upload, folder tree, move/share modals
│   │   ├── error/              # ErrorBoundary
│   │   ├── homepage/           # RecentSessionsList, AgentCard, ToolCard
│   │   ├── intelligence/       # Entity explorer, document intelligence, prompt manager
│   │   ├── layout/             # Perplexity-style: SimplePageHeader, PageContainer, HomeButton, BackButton
│   │   ├── layouts/            # TopNav, MobileNav, BottomTabBar
│   │   ├── marketing/          # Feature detail layout, footer, nav, CTA sections
│   │   ├── session/            # SessionHeader, QAPair, SourceCard
│   │   ├── settings/           # Profile, appearance, usage, connected apps
│   │   ├── shared/             # ExportModal
│   │   ├── ui/                 # shadcn/ui primitives + ThinkingSkeleton, ThemeToggle, LoadingOverlay
│   │   └── workflows/          # Studio builder, history, 15 section types (tables, charts, flashcards, quizzes, etc.)
│   │
│   ├── features/
│   │   ├── bookkeeper/         # Invoice extraction, vendor matching, financial analytics
│   │   │   ├── components/     # InvoiceUploadModal, ExtractionResults, VendorMatching
│   │   │   ├── hooks/          # useInvoiceExtraction, useVendorMatching
│   │   │   ├── store.ts
│   │   │   └── types.ts
│   │   └── research/           # Research agent sessions
│   │       ├── components/     # ResearchSessionsPanel, DocumentSelectorModal
│   │       ├── pages/          # ResearchPage
│   │       └── stores/         # research-store.ts
│   │
│   ├── hooks/
│   │   ├── use-studio-suggestion.ts # Smart Chat→Studio suggestion hook (dual trigger)
│   │   └── use-export.ts       # CSV/JSON export hook
│   │
│   ├── lib/
│   │   ├── api.ts              # Axios client (auth, trailing slash, timing interceptors)
│   │   ├── api-transformer.ts  # snake_case ↔ camelCase key transformation
│   │   ├── studio-suggestion-classifier.ts # Intent classifier (9 rules, exponential confidence)
│   │   ├── logger.ts           # Structured logging + error tracking
│   │   └── utils.ts            # cn() classname utility
│   │
│   ├── pages/
│   │   └── dashboard/          # Page components (chat, documents, admin, etc.)
│   │
│   ├── stores/                 # Zustand (client-only state)
│   │   ├── auth-store.ts       # Auth state, login/logout, token management
│   │   ├── chat-store.ts       # Sessions, messages, mapApiMessage helper
│   │   ├── documents-store.ts  # Document CRUD, folders, pagination
│   │   ├── workflow-store.ts   # Workflow execution state
│   │   └── workflow-builder-store.ts # Studio builder state
│   │
│   ├── types/
│   │   ├── chat.ts             # Message, ChatSession, SourceAttribution
│   │   ├── citations.ts        # Shared SourceAttribution type
│   │   └── unified-sessions.ts # Session union types
│   │
│   └── styles/
│       ├── globals.css         # Tailwind directives + @config bridge + CSS variables
│       └── cyber-theme.css     # Dark theme + animations
│
├── e2e/                        # Playwright E2E tests
├── package.json
├── next.config.ts              # Next.js config (redirects, security headers, optimizations)
├── tsconfig.json               # TypeScript config (unified, ES2022, bundler resolution)
├── tailwind.config.js          # Tailwind v3-style JS config (custom colors, plugins)
├── postcss.config.js           # PostCSS with @tailwindcss/postcss (v4 plugin)
├── vitest.config.ts            # Vitest test configuration
├── eslint.config.js            # ESLint flat config
└── playwright.config.ts        # E2E test config
```

## Routing (Next.js App Router)

File-based routing using the `app/` directory with route groups. Legacy `/dashboard/*` paths redirect via `next.config.ts`.

**Route Groups:**
- `(auth)` — Login/register pages with auth layout (no nav guard)
- `(protected)` — All authenticated pages with auth guard layout

**Auth Routes:**

| Route | File | Description |
|-------|------|-------------|
| `/login` | `app/(auth)/login/page.tsx` | Email/password login |
| `/register` | `app/(auth)/register/page.tsx` | User registration |
| `/forgot-password` | `app/(auth)/forgot-password/page.tsx` | Password reset request |
| `/reset-password` | `app/(auth)/reset-password/page.tsx` | Password reset form |

**Protected Routes:**

| Route | File | Description |
|-------|------|-------------|
| `/` | `app/page.tsx` | Home page with recent sessions |
| `/chat` | `app/(protected)/chat/page.tsx` | RAG chat with Sources sidebar |
| `/chat/sessions/:id` | `app/(protected)/chat/sessions/[sessionId]/page.tsx` | Specific chat session |
| `/documents` | `app/(protected)/documents/page.tsx` | Document management + folder tree |
| `/studio` | `app/(protected)/studio/page.tsx` | Workflow builder (replaced Intelligence page) |
| `/studio/history` | `app/(protected)/studio/history/page.tsx` | Workflow execution history |
| `/studio/history/:id` | `app/(protected)/studio/history/[id]/page.tsx` | Single workflow result |
| `/settings` | `app/(protected)/settings/page.tsx` | User preferences, usage, connected apps |

**Share Routes:**

| Route | File | Description |
|-------|------|-------------|
| `/share/:token` | `app/share/[token]/page.tsx` | Shared session view |
| `/share/chat/:token` | `app/share/chat/[token]/page.tsx` | Shared chat view |

**Marketing Routes** (15 pages):

| Route | Description |
|-------|-------------|
| `/features` | Feature overview |
| `/features/rag-pipeline` | RAG pipeline detail |
| `/features/knowledge-graph` | Knowledge Graph detail |
| `/features/multimodal` | Multimodal processing |
| `/features/studio` | Studio/workflow detail |
| `/features/connectors` | OAuth connectors |
| `/features/visual-search` | Visual search detail |
| `/use-cases/healthcare` | Healthcare use case |
| `/use-cases/legal` | Legal use case |
| `/use-cases/education` | Education use case |
| `/use-cases/finance` | Finance use case |
| `/use-cases/research` | Research use case |
| `/tools/pdf-to-text` | PDF quick tool |
| `/tools/image-to-text` | Image quick tool |
| `/tools/audio-to-text` | Audio quick tool |

**Redirects** (in `next.config.ts`):
- `/dashboard/*` → `/` (backward compat)
- `/research/*` → `/chat`
- `/analytics` → `/settings?tab=usage`
- `/chat/new` → `/chat`

## State Management (TanStack Query v5 + Zustand v5)

**Server state** is managed by TanStack Query (20 hooks across `src/hooks/queries/` and `src/hooks/mutations/`). **Client-only state** uses Zustand.

### TanStack Query Hooks

| Directory | Hooks |
|-----------|-------|
| `hooks/queries/` | `use-chat`, `use-documents-queries`, `use-workflows`, `use-admin`, `use-connectors`, `use-intelligence`, `use-evaluation`, `use-usage` |
| `hooks/mutations/` | `use-chat-mutations`, `use-document-mutations`, `use-workflow-mutations`, `use-admin-mutations`, `use-connector-mutations`, `use-intelligence-mutations` |

Query client config (`lib/query-client.ts`): `staleTime: 60s`, `gcTime: 5min`, `retry: 2`, `refetchOnWindowFocus: false`.

### Zustand Stores (5)

| Store | Key State | Persistence |
|-------|-----------|-------------|
| `auth-store` | `token`, `user`, login/logout | - |
| `chat-store` | `sessions`, `messages`, `activeSessionId`, `selectedDocumentIds` | `sessions` to localStorage |
| `documents-store` | `documents`, `folders`, `currentFolderId`, pagination | - |
| `workflow-store` | Workflow execution state | - |
| `workflow-builder-store` | Studio builder state | - |

*Note: admin, analytics, intelligence, and evaluation stores were migrated to TanStack Query (Feb 2026).*

## API Layer

### Client Setup (`lib/api.ts`)

```
Base URL: process.env.NEXT_PUBLIC_API_URL || '/api/v1'
```

**Request interceptors** (in order):
1. Smart trailing slash handling for FastAPI endpoints
2. `camelCase → snake_case` key transformation (skips FormData)
3. Auth token + user context headers + timing metadata

**Response interceptors**:
1. `snake_case → camelCase` key transformation
2. Request duration logging (warns on >2s)
3. 401 → auto-logout (if token was present)

### Key API Patterns

```typescript
// All requests go through the configured axios instance
import api from '@/lib/api'

// GET with auto-transformed response
const { data } = await api.get('/documents')
// data.documentTitle (camelCase, transformed from document_title)

// POST with auto-transformed request body
await api.post('/chat/sessions', { sessionTitle: 'My Chat' })
// Sent as: { session_title: 'My Chat' }
```

## Components

### Layout (`components/layout/`)

Perplexity-style standalone page pattern (no sidebar):

| Component | Purpose |
|-----------|---------|
| `SimplePageHeader` | Header with left/right button slots |
| `PageContainer` | Centered content wrapper (`max-w-6xl`) |
| `HomeButton` | Navigate to `/` |
| `BackButton` | Navigate back |

All pages use a unified "D" gradient logo button in the header for home navigation.

### UI Primitives (`components/ui/`)

shadcn/ui components built on Radix UI:
- `button`, `input`, `textarea`, `select`, `checkbox`, `switch`, `slider`
- `card`, `dialog`, `sheet`, `dropdown-menu`, `popover`, `tabs`
- `table`, `badge`, `alert`, `progress`, `skeleton`, `scroll-area`
- `calendar`, `command-palette`, `label`
- Custom: `ThemeToggle`, `LoadingOverlay`, `ThinkingSkeleton`, `glass-card`, `animated-number`

### Chat (`components/chat/`)

| Component | Description |
|-----------|-------------|
| `chat-input` | Unified message input with `variant` prop (`chat` / `studio`), keyboard shortcuts, attachment menu |
| `message-bubble` | Individual message with streaming, citations, source cards |
| `message-list` | Scrollable message history with ThinkingSkeleton loading |
| `chat-sessions-panel` | Collapsible session list (10-session limit with toggle) |

### Citations (`components/citations/`)

Wikipedia-style superscript citation system:

| Component | Description |
|-----------|-------------|
| `CitationTooltip` | Multi-source Radix hover tooltip (title, snippet, page/domain). `delayDuration={200}` |
| `ResponseWithCitations` | Parses `[N]` markers → orange superscript numbers wrapped in `CitationTooltip` |
| `SourceDetailRow` | Source detail row (icon, title, snippet, page). Used in bottom sources popover |
| `useCitations` | Hook for citation parsing, grouping adjacent `[N]` markers |

**Citation Grouping**: `"Sacramento. [1][2][3]"` → superscript `1,2,3`. Adjacent markers (whitespace-only between) grouped together.

### Documents (`components/documents/`)

| Component | Description |
|-----------|-------------|
| `document-list` | Grid/list view with search and filters |
| `document-upload` | Drag-and-drop file uploader |
| `FolderTree` | Hierarchical folder navigation |
| `FolderBreadcrumb` | Breadcrumb path display |
| `MoveToFolderModal` | Move documents between folders |
| `ShareFolderModal` | Share folder with team members |

### Features

#### Bookkeeper (`features/bookkeeper/`)

AI-powered invoice processing:
- `InvoiceUploadModal` — Drag & drop upload with progress
- `InvoiceExtractionResults` — AI-extracted fields with confidence scores
- `VendorMatchingPanel` — 4-tier matching (exact → alias → fuzzy → semantic)
- `InvoiceFormWithAI` — Multi-step wizard (Upload → Extract → Review → Match)
- Analytics: `BookkeeperAnalyticsDashboard`, `VendorSpendingChart`, `CategoryBreakdownChart`

#### Research (`features/research/`)

Research agent with web search + RAG:
- `ResearchPage` — Three-panel layout (sessions | chat | sources)
- `ResearchSessionsPanel` — Collapsible session list (10-session limit)
- `DocumentSelectorModal` — Select documents for research context

## Styling

### Tailwind v4 with JS Config Bridge

```css
/* src/styles/globals.css */
@import "tailwindcss";
@config "../tailwind.config.js";  /* Required for v4 to load v3-style config */
```

The `tailwind.config.js` defines:
- Custom color scales: `chat`, `research`, `finance`, `orange`
- Radix-based color tokens: `border`, `input`, `ring`, `background`, etc.
- `darkMode: ["class"]` for class-based dark mode
- Plugins: `tailwindcss-animate`, `@tailwindcss/typography`

### PostCSS

```js
// postcss.config.js
{ '@tailwindcss/postcss': {}, autoprefixer: {} }
```

## Development

### Prerequisites

- Node.js 18+
- npm 9+

### Setup

```bash
npm install          # Install dependencies
npm run dev          # Start Next.js dev server (localhost:3000, Turbopack)
npm run build        # Next.js production build
npm run start        # Start production server
npm run lint         # Next.js ESLint
npm test             # Vitest unit tests
npm run test:e2e     # Playwright E2E tests
```

### Testing

**Unit Tests (Vitest)**
```bash
npm test                    # Run all tests
npm run test:watch          # Watch mode
npm run test:coverage       # Coverage report (v8 provider)
```

**E2E Tests (Playwright)**
```bash
npx playwright install      # Install browsers
npx playwright test         # Run E2E tests
npx playwright test --ui    # Interactive UI mode
```

### Code Quality

```bash
npm run lint                # Next.js ESLint
npx tsc --noEmit            # TypeScript type check
```

## Environment Variables

```bash
# .env.local (dev)
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1

# Production (Vercel)
NEXT_PUBLIC_API_URL=https://api.example.com/api/v1
```

## Build & Deployment

### Next.js Config

```typescript
// next.config.ts
- React Strict Mode enabled
- ESLint: ignoreDuringBuilds (pre-existing warnings)
- Redirects: 13 backward-compatible /dashboard/* → /* redirects
- Security headers: X-Frame-Options DENY, X-Content-Type-Options nosniff, strict Referrer-Policy
- Experimental: optimizePackageImports for lucide-react, recharts, framer-motion, date-fns
```

### TypeScript Config

- Target: ES2022
- Module: ESNext
- JSX: preserve (Next.js handles transformation)
- Strict mode enabled
- Path alias: `@/*` → `./src/*`
- Module resolution: bundler
- Plugin: Next.js TypeScript plugin

### Vercel Deployment

- **Root Directory**: `frontend` (monorepo structure)
- **Build Command**: `npm install && npm run build`
- **Output Directory**: `.next` (Next.js default)
- **Framework**: Next.js (auto-detected)
- **GitHub**: Auto-deploy on push to `main`

## Analytics

Dual-send analytics via PostHog (primary) + GA4 (secondary), configured in `src/lib/analytics.ts`:
- `initAnalytics()` — Initialize PostHog on app mount
- `identifyUser(userId, properties?)` — Identify user in PostHog
- `trackEvent(event, properties?)` — Dual-send to both PostHog and GA4
- `resetAnalytics()` — Clear identity on logout

Env vars: `NEXT_PUBLIC_POSTHOG_KEY`, `NEXT_PUBLIC_GA4_ID` (no-op if not set).

## Architecture

- **Framework**: Next.js 15 App Router with `'use client'` pages (SPA behavior)
- **Components**: Functional components with hooks, no class components
- **Styling**: Tailwind CSS v4 with shadcn/ui primitives
- **State**: TanStack Query v5 (server state) + Zustand v5 (client-only state)
- **API**: Axios with automatic snake_case ↔ camelCase transformation
- **Routing**: Next.js file-based App Router with route groups
- **Forms**: React Hook Form + Zod validation
- **Fonts**: Inter (body) + Patrick Hand (display), loaded from Google Fonts
- **Animations**: Framer Motion for page transitions and UI effects
- **Error Handling**: ErrorBoundary + structured logger + toast notifications (Sonner)
- **Analytics**: PostHog + GA4 dual-send (env-var gated)
- **SEO**: Next.js Metadata API, OpenGraph images, robots.txt, sitemap.xml, JSON-LD
- **Bundle Analysis**: `@next/bundle-analyzer` (`ANALYZE=true npm run build`)

## License

Proprietary - Leepi.ai
