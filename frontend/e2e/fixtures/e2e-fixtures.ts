/**
 * Custom Playwright fixtures for Leepi E2E tests.
 *
 * Provides pre-authenticated API client, test documents, test chat sessions,
 * and automatic network request capture (attached to Allure reports).
 */

import { test as base, expect } from '@playwright/test';
import * as allure from 'allure-js-commons';
import { E2EApiClient } from '../helpers/api-client';
import { readTestState } from './test-data';
import { waitForDocumentReady } from '../helpers/polling';

interface CapturedRequest {
  method: string;
  url: string;
  status: number;
  duration: number;
  responseSize: number;
}

export const test = base.extend<{
  /** Pre-authenticated API client for backend calls. */
  apiClient: E2EApiClient;
  /** A document uploaded via API, ready for use. Cleaned up after test. */
  testDocument: { id: string; title: string };
  /** A chat session created via API. Cleaned up after test. */
  testChatSession: { id: string };
}>({
  // Override page fixture to capture network requests for Allure
  page: async ({ page }, use, testInfo) => {
    const captured: CapturedRequest[] = [];
    const pending = new Map<string, number>();

    page.on('request', (req) => {
      const url = req.url();
      if (url.includes('/api/') || url.includes('/auth/')) {
        pending.set(`${req.method()}:${url}`, Date.now());
      }
    });

    page.on('response', async (res) => {
      const key = `${res.request().method()}:${res.url()}`;
      const startTime = pending.get(key);
      if (startTime !== undefined) {
        pending.delete(key);
        let size = 0;
        try {
          const body = await res.body();
          size = body.length;
        } catch {
          // Response body may not be available
        }
        captured.push({
          method: res.request().method(),
          url: res.url(),
          status: res.status(),
          duration: Date.now() - startTime,
          responseSize: size,
        });
      }
    });

    await use(page);

    // After test: attach network summary to Allure
    if (captured.length > 0) {
      await allure.step(`Network: ${captured.length} API calls`, async () => {
        const table = captured
          .map(
            (r) =>
              `${r.method.padEnd(6)} ${r.status} ${r.duration.toString().padStart(5)}ms  ${r.url.replace(/https?:\/\/[^/]+/, '')}`,
          )
          .join('\n');

        await testInfo.attach('network-requests', {
          body: Buffer.from(table),
          contentType: 'text/plain',
        });

        await testInfo.attach('network-requests.json', {
          body: Buffer.from(JSON.stringify(captured, null, 2)),
          contentType: 'application/json',
        });
      });
    }
  },

  apiClient: async ({}, use) => {
    const state = readTestState();
    const client = new E2EApiClient();
    await client.login(state.email, state.password);
    await use(client);
  },

  testDocument: async ({ apiClient }, use) => {
    const doc = await apiClient.uploadDocument('sample-doc.txt');
    await waitForDocumentReady(apiClient, doc.id);
    await use({ id: doc.id, title: 'sample-doc.txt' });
    // Cleanup
    await apiClient.deleteDocument(doc.id).catch(() => {});
  },

  testChatSession: async ({ apiClient }, use) => {
    const session = await apiClient.createChatSession(`E2E ${Date.now()}`);
    await use(session);
    // Cleanup
    await apiClient.deleteChatSession(session.id).catch(() => {});
  },
});

export { expect };
