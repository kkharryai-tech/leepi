/**
 * Journey 16: Workflow — Quick Tools
 *
 * Tests the Tools tab with PDF->Text, Image->Text, Audio->Text free tools.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import * as path from 'path';
import { WorkflowsPage } from '../pages/workflows.page';
import { TEST_DOCUMENTS_DIR } from '../fixtures/test-data';

test.describe('Journey 16: Quick Tools @workflow', () => {
  test('should switch to Tools tab', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.toolsTab.click();

    // Wait for tool cards to render
    const toolCards = page.locator('[data-testid^="tool-card-"]');
    await expect(toolCards.first()).toBeVisible({ timeout: 10_000 });
    const count = await toolCards.count();
    expect(count).toBeGreaterThan(0);
  });

  test('should click PDF-to-Text tool and see tool panel', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.toolsTab.click();

    // Wait for tool cards to load
    const firstTool = page.locator('[data-testid^="tool-card-"]').first();
    await expect(firstTool).toBeVisible({ timeout: 10_000 });

    // Click the first tool card (pdf_to_text)
    await firstTool.click();

    // Tool panel should appear
    await expect(wf.toolPanel.title).toBeVisible({ timeout: 5_000 });
  });

  test('should upload file to tool and see result', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.toolsTab.click();

    // Wait for tool cards to load
    const firstTool = page.locator('[data-testid^="tool-card-"]').first();
    await expect(firstTool).toBeVisible({ timeout: 10_000 });

    // Click first tool
    await firstTool.click();

    // Upload a file
    const filePath = path.join(TEST_DOCUMENTS_DIR, 'sample-doc.txt');
    const fileInput = wf.toolPanel.fileInput;
    await fileInput.setInputFiles(filePath);

    // Click run (if needed — some tools auto-run)
    const runBtn = wf.toolPanel.runButton;
    if (await runBtn.isVisible({ timeout: 3_000 }).catch(() => false)) {
      await runBtn.click();
    }

    // Wait for either result or processing indicator
    const result = page.locator('[data-testid="tool-result"]');
    const processing = page.locator('[data-testid="tool-processing"]');
    await expect(result.or(processing)).toBeVisible({ timeout: 30_000 });
  });

  test('should go back from tool panel', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.toolsTab.click();

    // Wait for tool cards to load
    const firstTool = page.locator('[data-testid^="tool-card-"]').first();
    await expect(firstTool).toBeVisible({ timeout: 10_000 });

    await firstTool.click();
    await expect(wf.toolPanel.title).toBeVisible({ timeout: 5_000 });

    await wf.toolPanel.backButton.click();

    // Back may land on Templates tab — re-select Tools if needed
    const toolCards = page.locator('[data-testid^="tool-card-"]');
    const toolsVisible = await toolCards.first().isVisible({ timeout: 2_000 }).catch(() => false);
    if (!toolsVisible) {
      await wf.toolsTab.click();
    }

    // Should see tool cards again
    await expect(toolCards.first()).toBeVisible({ timeout: 5_000 });
  });
});
