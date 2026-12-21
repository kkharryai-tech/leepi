/**
 * Journey 5: Document Upload (PDF/TXT)
 *
 * Tests uploading a document via API, waiting for processing, and confirming
 * it appears in the documents list UI.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';
import { DocumentsPage } from '../pages/documents.page';
import { waitForDocumentReady } from '../helpers/polling';

test.describe('Journey 5: Document Upload @critical @documents', () => {
  test.beforeEach(async () => {
    await tagJourney('Documents', 5);
    await tagSeverity(['@critical']);
  });

  test('should navigate to documents page', async ({ page }) => {
    await allureStep('Navigate to documents page', async () => {
      const docs = new DocumentsPage(page);
      await docs.goto();
      await docs.waitForReady();
    });
  });

  test('should upload a text document and see it in the list', async ({ page, apiClient }, testInfo) => {
    const uploaded = await allureStep('Upload document via API', async () => {
      return apiClient.uploadDocument('sample-doc.txt');
    });

    await allureStep('Wait for processing', async () => {
      await waitForDocumentReady(apiClient, uploaded.id);
    });

    await allureStep('Navigate to documents page', async () => {
      const docs = new DocumentsPage(page);
      await docs.goto();
      await docs.waitForReady();
    });

    await allureStep('Verify document visible', async () => {
      const docs = new DocumentsPage(page);
      await docs.expectDocumentVisible(/sample-doc/i);
    });

    await testInfo.attach('after-document-visible', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });

    // Cleanup
    await apiClient.deleteDocument(uploaded.id).catch(() => {});
  });

  test('should upload a second document', async ({ page, apiClient }) => {
    const uploaded = await allureStep('Upload document via API', async () => {
      return apiClient.uploadDocument('sample-report.txt');
    });

    await allureStep('Wait for processing', async () => {
      await waitForDocumentReady(apiClient, uploaded.id);
    });

    await allureStep('Navigate to documents page', async () => {
      const docs = new DocumentsPage(page);
      await docs.goto();
      await docs.waitForReady();
    });

    await allureStep('Verify document visible', async () => {
      const docs = new DocumentsPage(page);
      await docs.expectDocumentVisible(/sample-report/i);
    });

    // Cleanup
    await apiClient.deleteDocument(uploaded.id).catch(() => {});
  });

  test('should show documents processing or completed', async ({ page, apiClient }) => {
    const uploaded = await allureStep('Upload document via API', async () => {
      return apiClient.uploadDocument('sample-doc.txt');
    });

    await allureStep('Wait for processing', async () => {
      await waitForDocumentReady(apiClient, uploaded.id);
    });

    await allureStep('Navigate to documents page and verify count', async () => {
      const docs = new DocumentsPage(page);
      await docs.goto();
      await docs.waitForReady();

      // At least one document should be visible
      const count = await docs.getDocumentCount();
      expect(count).toBeGreaterThanOrEqual(1);
    });

    // Cleanup
    await apiClient.deleteDocument(uploaded.id).catch(() => {});
  });
});
