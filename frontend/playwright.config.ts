/**
 * Playwright E2E configuration for Leepi.ai.
 *
 * Dual-environment: set E2E_ENV=local (default) or E2E_ENV=prod.
 * Auth strategy: "setup" project registers + logs in once,
 *   saves storageState for all journey specs.
 */

import { defineConfig, devices } from '@playwright/test';

const isLocal = (process.env.E2E_ENV || 'local') === 'local';
const isCI = !!process.env.CI;

const FRONTEND_URL = isLocal
  ? 'http://localhost:3000'
  : 'https://leepi.ai';

const STORAGE_STATE = './e2e/.auth/storageState.json';

export default defineConfig({
  testDir: './e2e/journeys',
  globalSetup: './e2e/global-setup.ts',
  globalTeardown: './e2e/global-teardown.ts',

  fullyParallel: false,
  timeout: 120_000,
  retries: isCI ? 2 : 0,
  workers: isCI ? 1 : 2,
  maxFailures: isCI ? 10 : undefined,

  reporter: [
    ['allure-playwright', {
      resultsDir: 'allure-results',
      detail: true,
      suiteTitle: true,
    }],
    ['list'],
  ],

  expect: {
    timeout: 15_000,
  },

  use: {
    baseURL: FRONTEND_URL,
    trace: isCI ? 'on-all-retries' : 'on-first-retry',
    screenshot: 'on',
    video: 'retain-on-failure',
    actionTimeout: 30_000,
    navigationTimeout: 30_000,
  },

  projects: [
    {
      name: 'setup',
      testMatch: /auth\.setup\.ts/,
      testDir: './e2e',
    },
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        storageState: STORAGE_STATE,
      },
      dependencies: ['setup'],
    },
    {
      name: 'smoke',
      use: {
        ...devices['Desktop Chrome'],
        storageState: STORAGE_STATE,
      },
      dependencies: ['setup'],
      grep: /@smoke/,
    },
  ],
});
