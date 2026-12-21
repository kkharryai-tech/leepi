/**
 * Journey 6: Multi-format Document Upload
 *
 * Tests uploading CSV and MD files via API and verifying they appear in the UI.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { DocumentsPage } from '../pages/documents.page';
import { waitForDocumentReady } from '../helpers/polling';

test.describe('Journey 6: Multi-format Upload @documents', () => {
  test('should upload CSV file', async ({ page, apiClient }) => {
    // Upload via API and wait for backend processing
    const uploaded = await apiClient.uploadDocument('test-spreadsheet.csv');
    await waitForDocumentReady(apiClient, uploaded.id);

    // Navigate to documents page and verify the document is visible
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();
    await docs.expectDocumentVisible(/test-spreadsheet/i);

    // Cleanup
    await apiClient.deleteDocument(uploaded.id).catch(() => {});
  });

  test('should upload Markdown file', async ({ page, apiClient }) => {
    // Upload via API and wait for backend processing
    const uploaded = await apiClient.uploadDocument('test-presentation.md');
    await waitForDocumentReady(apiClient, uploaded.id);

    // Navigate to documents page and verify the document is visible
    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();
    await docs.expectDocumentVisible(/test-presentation/i);

    // Cleanup
    await apiClient.deleteDocument(uploaded.id).catch(() => {});
  });

  test('should show all uploaded documents in the list', async ({ page, apiClient }) => {
    // Upload two documents to ensure non-zero count
    const doc1 = await apiClient.uploadDocument('sample-doc.txt');
    const doc2 = await apiClient.uploadDocument('test-spreadsheet.csv');
    await waitForDocumentReady(apiClient, doc1.id);
    await waitForDocumentReady(apiClient, doc2.id);

    const docs = new DocumentsPage(page);
    await docs.goto();
    await docs.waitForReady();

    const count = await docs.getDocumentCount();
    expect(count).toBeGreaterThan(0);

    // Cleanup
    await apiClient.deleteDocument(doc1.id).catch(() => {});
    await apiClient.deleteDocument(doc2.id).catch(() => {});
  });
});
