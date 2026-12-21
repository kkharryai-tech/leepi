/**
 * E2E Test Data — Dynamic credentials + env-aware URLs.
 *
 * Credentials are generated fresh per suite run (timestamp-based email).
 * Environment is selected via E2E_ENV env var: "local" (default) or "prod".
 */

import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

const env = (process.env.E2E_ENV || 'local') as 'local' | 'prod';

export const IS_LOCAL = env === 'local';

export const FRONTEND_URL = IS_LOCAL
  ? 'http://localhost:3000'
  : 'https://leepi.ai';

export const BACKEND_URL = IS_LOCAL
  ? 'http://localhost:8001'
  : 'https://api.example.com';

/** API through the Next.js proxy (same-origin, cookies work). */
export const API_BASE = `${FRONTEND_URL}/api/v1`;

/** Direct backend API (global setup/teardown, bypasses proxy). */
export const DIRECT_API = `${BACKEND_URL}/api/v1`;

// ---------------------------------------------------------------------------
// Dynamic credentials (one per suite run)
// ---------------------------------------------------------------------------

const STATE_FILE = path.join(__dirname, '..', '.test-state.json');

const ts = Date.now();

/** Default credentials generated at import-time. Global-setup may override. */
export const DEFAULT_EMAIL = `e2e-${ts}@test.leepi.ai`;
export const DEFAULT_PASSWORD = 'E2eTest1234!';
export const DEFAULT_NAME = `E2E User ${ts}`;

export interface TestState {
  email: string;
  password: string;
  name: string;
  timestamp: number;
}

export function writeTestState(state: TestState): void {
  fs.writeFileSync(STATE_FILE, JSON.stringify(state, null, 2));
}

export function readTestState(): TestState {
  if (!fs.existsSync(STATE_FILE)) {
    return {
      email: DEFAULT_EMAIL,
      password: DEFAULT_PASSWORD,
      name: DEFAULT_NAME,
      timestamp: ts,
    };
  }
  return JSON.parse(fs.readFileSync(STATE_FILE, 'utf-8'));
}

export function deleteTestState(): void {
  if (fs.existsSync(STATE_FILE)) {
    fs.unlinkSync(STATE_FILE);
  }
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

export const ROUTES = {
  login: '/login',
  register: '/register',
  forgotPassword: '/forgot-password',
  resetPassword: '/reset-password',
  chat: '/chat',
  documents: '/documents',
  workflows: '/studio',
  workflowsHistory: '/studio/history',
  analytics: '/analytics',
  settings: '/settings',
} as const;

// ---------------------------------------------------------------------------
// Timeouts (ms)
// ---------------------------------------------------------------------------

export const TIMEOUTS = {
  /** Document PENDING → COMPLETED polling (backend ~12s + FE poll interval + render lag) */
  docProcessing: 120_000,
  /** Workflow generate-and-run completion */
  workflowExecution: 120_000,
  /** Chat assistant response */
  chatResponse: 60_000,
  /** WebSocket connection established */
  wsConnect: 10_000,
  /** Polling interval between status checks */
  pollInterval: 3_000,
  /** Short UI action */
  uiAction: 5_000,
} as const;

// ---------------------------------------------------------------------------
// Test document paths (relative to fixtures/test-documents/)
// ---------------------------------------------------------------------------

export const TEST_DOCUMENTS_DIR = path.join(__dirname, 'test-documents');

export const TEST_DOCS = {
  sampleDoc: 'sample-doc.txt',
  sampleDocV2: 'sample-doc-v2.txt',
  sampleReport: 'sample-report.txt',
  spreadsheet: 'test-spreadsheet.csv',
  presentation: 'test-presentation.md',
  largeDoc: 'large-document.txt',
  jsonData: 'test-data.json',
} as const;

// ---------------------------------------------------------------------------
// Storage state path (Playwright auth)
// ---------------------------------------------------------------------------

export const STORAGE_STATE = path.join(__dirname, '..', '.auth', 'storageState.json');
