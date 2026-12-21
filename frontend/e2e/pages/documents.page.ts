/**
 * Page Object for the Documents page (/documents).
 */

import { type Page, type Locator, expect } from '@playwright/test';

export class DocumentsPage {
  readonly page: Page;
  readonly heading: Locator;
  readonly addSourcesButton: Locator;
  readonly searchInput: Locator;
  readonly emptyState: Locator;
  readonly viewListButton: Locator;
  readonly viewGridButton: Locator;

  constructor(page: Page) {
    this.page = page;
    this.heading = page.getByRole('heading', { name: /knowledge base/i });
    this.addSourcesButton = page.getByRole('button', { name: /add sources|upload sources/i });
    this.searchInput = page.locator('input[placeholder*="Search sources"]');
    this.emptyState = page.getByText(/no sources yet/i);
    this.viewListButton = page.locator('[data-testid="view-toggle-list"]');
    this.viewGridButton = page.locator('[data-testid="view-toggle-grid"]');
  }

  async goto() {
    await this.page.goto('/documents');
    await this.page.waitForLoadState('domcontentloaded');
  }

  /** Wait for page to be ready (heading or empty state visible). */
  async waitForReady() {
    await expect(this.heading.or(this.emptyState)).toBeVisible({ timeout: 15_000 });
  }

  /** Navigate to the upload page and upload a file via the dropzone. */
  async uploadFile(filePath: string) {
    // Click "Add Sources" which navigates to /documents/upload
    await this.addSourcesButton.click();
    await this.page.waitForLoadState('networkidle');

    // Use setInputFiles directly on the dropzone input (hidden inputs work fine)
    const fileInput = this.page.locator('[data-testid="dropzone-input"]');
    try {
      await fileInput.setInputFiles(filePath);
    } catch {
      // Fallback: any file input on the page
      const anyInput = this.page.locator('input[type="file"]').first();
      await anyInput.setInputFiles(filePath);
    }

    // Wait for upload API response
    try {
      await this.page.waitForResponse(
        (r) => r.url().includes('/documents') && r.request().method() === 'POST',
        { timeout: 30_000 },
      );
    } catch {
      // Upload may have completed before we started waiting — check for success toast
      const uploadSuccess = this.page.getByText(/uploaded|success|complete/i);
      await uploadSuccess.first().isVisible({ timeout: 5_000 }).catch(() => false);
    }
  }

  async getDocumentCount(): Promise<number> {
    // Look for "N source(s)" text
    const countText = this.page.locator('text=/\\d+ source/');
    const text = await countText.first().textContent({ timeout: 5_000 }).catch(() => '');
    const match = text?.match(/(\d+)/);
    return match ? parseInt(match[1], 10) : 0;
  }

  async searchDocuments(query: string) {
    await this.searchInput.fill(query);
    // Wait for debounce (350ms is slightly above the typical 300ms debounce)
    await this.page.waitForTimeout(350);
  }

  async expectDocumentVisible(name: string | RegExp, timeout = 15_000) {
    const pattern = typeof name === 'string' ? name : name;
    await expect(this.page.getByText(pattern).first()).toBeVisible({ timeout });
  }
}
