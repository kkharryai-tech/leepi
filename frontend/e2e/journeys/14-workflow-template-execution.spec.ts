/**
 * Journey 14: Studio — NanoApp Execution
 *
 * Tests browsing nanoApp types, clicking a card to open RunPanel,
 * selecting docs, executing, and seeing results.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';
import { WorkflowsPage } from '../pages/workflows.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 14: NanoApp Execution @critical @workflow', () => {
  test.beforeEach(async () => {
    await tagJourney('Workflow', 14);
    await tagSeverity(['@critical']);
  });

  test('should display Studio layout with NanoApps tab', async ({ page }) => {
    await allureStep('Navigate to Studio', async () => {
      const wf = new WorkflowsPage(page);
      await wf.goto();
    });

    await allureStep('Verify layout and NanoApps tab visible', async () => {
      const wf = new WorkflowsPage(page);
      await expect(wf.layout).toBeVisible({ timeout: 10_000 });
      await expect(wf.nanoAppsTab).toBeVisible();
    });
  });

  test('should show nanoApp type cards', async ({ page }) => {
    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio', async () => {
      await wf.goto();
    });

    await allureStep('Verify nanoApp cards visible', async () => {
      // NanoApps tab is default — cards should be visible immediately
      await expect(page.getByText('Kanban Board')).toBeVisible({ timeout: 10_000 });
      await expect(page.getByText('Bug Tracker')).toBeVisible();
      await expect(page.getByText('Flashcards')).toBeVisible();
      await expect(page.getByText('Checklist')).toBeVisible();
      await expect(page.getByText('Quiz')).toBeVisible();
      await expect(page.getByText('Summary Report')).toBeVisible();
    });
  });

  test('should click nanoApp card and see run panel', async ({ page }) => {
    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio', async () => {
      await wf.goto();
    });

    await allureStep('Click a nanoApp card', async () => {
      // Wait for cards to render
      await expect(page.getByText('Summary Report')).toBeVisible({ timeout: 10_000 });
      // Click Summary Report card — goes to RunPanel
      await wf.clickNanoAppCard('Summary Report');
    });

    await allureStep('Verify run panel visible', async () => {
      await expect(wf.runPanel.title).toBeVisible({ timeout: 5_000 });
      await expect(wf.runPanel.runButton).toBeVisible();
    });
  });

  test('should execute a nanoApp workflow and see results', async ({ page }, testInfo) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio', async () => {
      await wf.goto();
    });

    await allureStep('Select nanoApp', async () => {
      await expect(page.getByText('Summary Report')).toBeVisible({ timeout: 10_000 });
      await wf.clickNanoAppCard('Summary Report');
    });

    await allureStep('Configure run', async () => {
      const selectAll = wf.runPanel.selectAllDocs;
      if (await selectAll.isVisible({ timeout: 3_000 }).catch(() => false)) {
        await selectAll.click();
      }
    });

    await allureStep('Execute workflow', async () => {
      await wf.runPanel.runButton.click();
    });

    await allureStep('Verify results', async () => {
      await wf.waitForResults(TIMEOUTS.workflowExecution);

      const resultContent = page.locator(
        '[data-testid="markdown-content"], [data-testid="checklist-content"], [data-testid="run-again-button"]'
      );
      await expect(resultContent.first()).toBeVisible({ timeout: 10_000 });
    });

    await testInfo.attach('after-workflow-results', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });
  });

  test('should go back from run panel to nanoApp cards', async ({ page }) => {
    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio', async () => {
      await wf.goto();
    });

    await allureStep('Click nanoApp card', async () => {
      await expect(page.getByText('Checklist')).toBeVisible({ timeout: 10_000 });
      await wf.clickNanoAppCard('Checklist');
      await expect(wf.runPanel.title).toBeVisible({ timeout: 5_000 });
    });

    await allureStep('Click back and verify nanoApp cards return', async () => {
      await wf.runPanel.backButton.click();
      // NanoApp cards should be visible again
      await expect(page.getByText('Kanban Board')).toBeVisible({ timeout: 5_000 });
      await expect(page.getByText('Bug Tracker')).toBeVisible();
    });
  });

  test('should render interactive controls on generated sections', async ({ page }, testInfo) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);

    await allureStep('Navigate to Studio and run Summary', async () => {
      await wf.goto();
      await expect(page.getByText('Summary Report')).toBeVisible({ timeout: 10_000 });
      await wf.clickNanoAppCard('Summary Report');

      const selectAll = wf.runPanel.selectAllDocs;
      if (await selectAll.isVisible({ timeout: 3_000 }).catch(() => false)) {
        await selectAll.click();
      }
      await wf.runPanel.runButton.click();
    });

    await allureStep('Wait for results and verify sections rendered', async () => {
      await wf.waitForResults(TIMEOUTS.workflowExecution);

      // At least one section card should be visible
      const sections = page.locator('[class*="Card"]');
      await expect(sections.first()).toBeVisible({ timeout: 10_000 });
    });

    await testInfo.attach('section-rendering', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });
  });
});
