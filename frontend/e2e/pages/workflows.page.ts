/**
 * Page Object for the Studio page (/studio).
 */

import { type Page, type Locator, expect } from '@playwright/test';
import { TIMEOUTS } from '../fixtures/test-data';

export class WorkflowsPage {
  readonly page: Page;
  readonly layout: Locator;
  readonly aiBar: Locator;
  readonly aiPromptInput: Locator;
  readonly generateButton: Locator;
  readonly nanoAppsTab: Locator;
  readonly toolsTab: Locator;

  constructor(page: Page) {
    this.page = page;
    this.layout = page.locator('[data-testid="workflow-layout"]');
    this.aiBar = page.locator('[data-testid="workflow-ai-bar"]');
    this.aiPromptInput = page.locator('[data-testid="ai-prompt-input"]');
    this.generateButton = page.locator('[data-testid="ai-generate-button"]');
    this.nanoAppsTab = page.locator('[data-testid="tab-nano-apps"]');
    this.toolsTab = page.locator('[data-testid="tab-tools"]');
  }

  async goto() {
    await this.page.goto('/studio');
    await this.page.waitForLoadState('domcontentloaded');
  }

  /** Type a prompt and click Generate & Run. */
  async generateAndRun(prompt: string) {
    await this.aiPromptInput.fill(prompt);
    await this.generateButton.click();
  }

  /** Click a nanoApp card by name text. */
  async clickNanoAppCard(name: string) {
    await this.page.getByText(name, { exact: true }).click();
  }

  /** Click a tool card by type. */
  async clickToolCard(type: string) {
    await this.page.locator(`[data-testid="tool-card-${type}"]`).click();
  }

  /** Wait for workflow results to appear (SmartCardRenderer). */
  async waitForResults(timeout = TIMEOUTS.workflowExecution) {
    await this.page.waitForSelector(
      '[data-testid="markdown-content"], [data-testid="checklist-content"], [data-testid="run-again-button"]',
      { timeout },
    );
  }

  /** Get the run panel. */
  get runPanel() {
    return {
      title: this.page.locator('[data-testid="run-panel-title"]'),
      runButton: this.page.locator('[data-testid="run-button"]'),
      backButton: this.page.locator('[data-testid="run-panel-back"]'),
      selectAllDocs: this.page.locator('[data-testid="select-all-docs"]'),
    };
  }

  /** Get the tool panel. */
  get toolPanel() {
    return {
      title: this.page.locator('[data-testid="tool-panel-title"]'),
      fileInput: this.page.locator('[data-testid="tool-file-input"]'),
      runButton: this.page.locator('[data-testid="tool-run-button"]'),
      result: this.page.locator('[data-testid="tool-result"]'),
      processing: this.page.locator('[data-testid="tool-processing"]'),
      backButton: this.page.locator('[data-testid="tool-panel-back"]'),
      copyButton: this.page.locator('[data-testid="tool-copy-button"]'),
      newButton: this.page.locator('[data-testid="tool-new-button"]'),
    };
  }
}
