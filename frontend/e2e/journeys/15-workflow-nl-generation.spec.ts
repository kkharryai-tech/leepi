/**
 * Journey 15: Workflow — NL Generation
 *
 * Tests the AI prompt bar for natural language workflow generation.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { WorkflowsPage } from '../pages/workflows.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 15: NL Workflow Generation @slow @workflow', () => {
  test('should display AI prompt bar', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await expect(wf.aiBar).toBeVisible({ timeout: 10_000 });
    await expect(wf.aiPromptInput).toBeVisible();
    await expect(wf.generateButton).toBeVisible();
  });

  test('should type in AI prompt input', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    await wf.aiPromptInput.fill('Create a summary of my documents');
    const value = await wf.aiPromptInput.inputValue();
    expect(value).toBe('Create a summary of my documents');
  });

  test('should have rotating placeholder text', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    // The placeholder is rendered as an animated overlay span (not native placeholder attr)
    // Check either native placeholder OR the overlay motion.span text
    const nativePlaceholder = await wf.aiPromptInput.getAttribute('placeholder');
    if (nativePlaceholder) {
      expect(nativePlaceholder.length).toBeGreaterThan(5);
    } else {
      // Animated placeholder overlay — find any visible text near the input
      const inputParent = wf.aiPromptInput.locator('..');

      // Wait for parent to be visible and have text content
      await expect(inputParent).toBeVisible({ timeout: 5_000 });

      const parentText = await inputParent.textContent().catch(() => '');
      expect(parentText?.length).toBeGreaterThan(5);
    }
  });

  test('should generate workflow from prompt and show results', async ({ page }) => {
    test.setTimeout(TIMEOUTS.workflowExecution + 30_000);

    const wf = new WorkflowsPage(page);
    await wf.goto();

    // Type a prompt and generate
    await wf.generateAndRun('Create a brief summary of my uploaded documents');

    // Wait for results to appear
    await wf.waitForResults(TIMEOUTS.workflowExecution);

    // Should see rendered sections or run-again button
    const resultContent = page.locator(
      '[data-testid="markdown-content"], [data-testid="checklist-content"], [data-testid="run-again-button"]'
    );
    await expect(resultContent.first()).toBeVisible({ timeout: 10_000 });
  });

  test('should see sidebar on studio page', async ({ page }) => {
    const wf = new WorkflowsPage(page);
    await wf.goto();

    // Sidebar is collapsed by default — verify it exists in the DOM (hidden is ok)
    const sidebar = page.locator('[data-testid="workflow-sidebar"]');
    await expect(sidebar).toBeAttached({ timeout: 10_000 });
  });
});
