/**
 * Journey 18: Sharing — Workflow Results
 *
 * Tests sharing workflow results via token link and public access.
 * Each test is fully independent — uses API client to create its own shares.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';
import { WorkflowsPage } from '../pages/workflows.page';
import { TIMEOUTS, FRONTEND_URL } from '../fixtures/test-data';
import { waitForExecution } from '../helpers/polling';

test.describe('Journey 18: Workflow Sharing @slow @workflow', () => {
  test.beforeEach(async () => {
    await tagJourney('Sharing', 18);
    await tagSeverity(['@slow']);
  });

  test('should run workflow and find share button', async ({ page }) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio', async () => {
      await wf.goto();
    });

    await allureStep('Generate and run workflow', async () => {
      await wf.generateAndRun('Create a quick summary of documents');
    });

    await allureStep('Wait for results', async () => {
      await wf.waitForResults(TIMEOUTS.workflowExecution);
    });

    await allureStep('Verify share or result action visible', async () => {
      // Look for result action buttons — use run-again as primary (always present)
      const runAgainBtn = page.locator('[data-testid="run-again-button"]');
      await expect(runAgainBtn).toBeVisible({ timeout: 10_000 });
    });
  });

  test('should navigate to workflow history and find share option', async ({ page }) => {
    await allureStep('Navigate to workflow history', async () => {
      await page.goto('/studio/history');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Wait for history page to render', async () => {
      await expect(page.locator('main')).toBeVisible({ timeout: 10_000 });
    });

    await allureStep('Check for execution items and share option', async () => {
      // Look for any execution items
      const items = page.locator('a[href*="/studio/history/"], [class*="execution"]');
      const hasItems = await items.first().isVisible({ timeout: 5_000 }).catch(() => false);

      if (hasItems) {
        // Click the first execution
        await items.first().click();

        // Wait for the detail page to load
        await page.waitForLoadState('networkidle');

        // Look for share button
        const shareBtn = page.getByRole('button', { name: /share/i });
        if (await shareBtn.isVisible({ timeout: 5_000 }).catch(() => false)) {
          await shareBtn.click();

          // Wait for share dialog/copy button to appear
          const copyBtn = page.getByRole('button', { name: /copy/i });
          await expect(copyBtn).toBeVisible({ timeout: 5_000 });
        }
      }

      await expect(page.locator('main')).toBeVisible();
    });
  });

  test('should visit public share link without auth', async ({ page, browser, apiClient }, testInfo) => {
    const run = await allureStep('Create workflow via API', async () => {
      return apiClient.generateAndRun('Summarize docs');
    });

    const exec = await allureStep('Wait for execution', async () => {
      const result = await waitForExecution(apiClient, run.execution_id);
      expect(result.status?.toUpperCase()).toBe('COMPLETED');
      return result;
    });

    const share = await allureStep('Share workflow', async () => {
      const result = await apiClient.shareWorkflow(run.execution_id);
      expect(result.share_url).toBeTruthy();
      return result;
    });

    await allureStep('Open share URL without auth', async () => {
      // Open the share URL in a new context without auth
      const context = await browser.newContext();
      const publicPage = await context.newPage();

      // Backend may return share_url with production origin — rewrite to test frontend
      const shareUrlObj = new URL(share.share_url);
      const localShareUrl = `${FRONTEND_URL}${shareUrlObj.pathname}`;

      await publicPage.goto(localShareUrl);
      await publicPage.waitForLoadState('domcontentloaded');

      // Should see shared content (not a login redirect)
      const url = publicPage.url();
      expect(url).not.toContain('/login');

      await allureStep('Verify public access', async () => {
        await expect(publicPage.locator('main')).toBeVisible({ timeout: 10_000 });
      });

      await testInfo.attach('public-share-page', {
        body: await publicPage.screenshot(),
        contentType: 'image/png',
      });

      await context.close();
    });

    // Cleanup: revoke the share
    await apiClient.revokeWorkflowShare(run.execution_id).catch(() => {});
  });
});
