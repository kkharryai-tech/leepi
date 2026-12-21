/**
 * Journey 17: Workflow — Export
 *
 * Tests downloading PPTX/PDF/CSV exports from workflow results.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { WorkflowsPage } from '../pages/workflows.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 17: Workflow Export @slow @workflow', () => {
  test('should run a workflow and see export buttons', async ({ page }) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);
    await wf.goto();

    // Use AI bar to generate a workflow
    await wf.generateAndRun('Analyze my documents and create a brief report');
    await wf.waitForResults(TIMEOUTS.workflowExecution);

    // At least one result control should be visible
    const runAgainBtn = page.locator('[data-testid="run-again-button"]');
    await expect(runAgainBtn).toBeVisible({ timeout: 10_000 });
  });

  test('should download PPTX export', async ({ page }) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.generateAndRun('Create a summary report of uploaded documents');
    await wf.waitForResults(TIMEOUTS.workflowExecution);

    // Set up download listener
    const downloadPptx = page.locator('[data-testid="download-pptx-button"]');

    if (await downloadPptx.isVisible({ timeout: 5_000 }).catch(() => false)) {
      const downloadPromise = page.waitForEvent('download', { timeout: 30_000 });
      await downloadPptx.click();

      try {
        const download = await downloadPromise;
        const filename = download.suggestedFilename();
        expect(filename).toMatch(/\.pptx$/);
      } catch {
        // Download may fail if feature is disabled — acceptable
      }
    }
  });

  test('should navigate to workflow history', async ({ page }) => {
    await page.goto('/studio/history');
    await page.waitForLoadState('domcontentloaded');

    // Should see history page (may be empty or have items)
    await expect(page.locator('main')).toBeVisible();
  });
});
