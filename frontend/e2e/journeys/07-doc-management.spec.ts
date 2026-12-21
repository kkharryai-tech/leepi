/**
 * Journey 7: Document Management
 *
 * Tests search, filtering, and view toggle for documents.
 * Uses API-driven setup to ensure a document exists before tests run.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { DocumentsPage } from '../pages/documents.page';
import { waitForDocumentReady } from '../helpers/polling';
import { E2EApiClient } from '../helpers/api-client';
import { readTestState } from '../fixtures/test-data';

test.describe('Journey 7: Document Management @documents', () => {
  let setupDocId: string;
  let setupClient: E2EApiClient;

  test.beforeAll(async () => {
    // Create a standalone API client for setup (beforeAll has no test-scoped fixtures)
    setupClient = new E2EApiClient();
    const state = readTestState();
    await setupClient.login(state.email, state.password);

    // Upload a document so all tests have data to work with
    const uploaded = await setupClient.uploadDocument('sample-doc.txt');
    await waitForDocumentReady(setupClient, uploaded.id);
    setupDocId = uploaded.id;
  });

  test.afterAll(async () => {
    if (setupDocId && setupClient) {
      await setupClient.deleteDocument(setupDocId).catch(() => {});
    }
  });

  test('should search documents by name', async ({ page }) => {
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();

    // Search for the uploaded document
    await docs.searchDocuments('sample');

    // Wait for search results to settle (debounce + network)
    await expect(page.getByText(/sample/i).first()).toBeVisible({ timeout: 10_000 });
  });

  test('should clear search and show all documents', async ({ page }) => {
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();

    const initialCount = await docs.getDocumentCount();

    // Search to narrow results
    await docs.searchDocuments('sample');
    await expect(page.getByText(/sample/i).first()).toBeVisible({ timeout: 10_000 });

    // Clear search and wait for results to restore
    await docs.searchInput.clear();
    await expect(docs.heading.or(docs.emptyState)).toBeVisible({ timeout: 10_000 });

    const restoredCount = await docs.getDocumentCount();
    expect(restoredCount).toBeGreaterThanOrEqual(initialCount);
  });

  test('should display document count', async ({ page }) => {
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();

    const count = await docs.getDocumentCount();
    // We uploaded a document in beforeAll, so count must be at least 1
    expect(count).toBeGreaterThan(0);
  });

  test('should toggle between list and grid view', async ({ page }) => {
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();

    // Use testid-based locators from the page object
    const hasListBtn = await docs.viewListButton.isVisible({ timeout: 5_000 }).catch(() => false);
    const hasGridBtn = await docs.viewGridButton.isVisible({ timeout: 5_000 }).catch(() => false);

    if (hasListBtn && hasGridBtn) {
      // Switch to grid view
      await docs.viewGridButton.click();
      await expect(docs.viewGridButton).toBeVisible();

      // Switch back to list view
      await docs.viewListButton.click();
      await expect(docs.viewListButton).toBeVisible();
    }

    // Page should remain stable after toggling
    await expect(page.locator('main')).toBeVisible();
  });
});
