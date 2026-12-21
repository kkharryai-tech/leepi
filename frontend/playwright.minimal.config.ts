import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
    testDir: './e2e',
    fullyParallel: true,
    reporter: 'list',
    globalSetup: './e2e/global-setup.ts',
    globalTeardown: './e2e/global-teardown.ts',
    timeout: 180000,
    use: {
        baseURL: 'http://127.0.0.1:5173',
        trace: 'on-first-retry',
        actionTimeout: 60000,
        navigationTimeout: 60000,
        storageState: 'e2e/.test-state.json',
    },
    projects: [
        {
            name: 'chromium',
            use: { ...devices['Desktop Chrome'] },
        },
    ],
});
