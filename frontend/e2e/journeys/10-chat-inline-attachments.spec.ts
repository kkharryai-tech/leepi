/**
 * Journey 10: Chat — Inline Attachments
 *
 * Tests the "+" attachment menu, file upload, and library selector.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import * as path from 'path';
import { ChatPage } from '../pages/chat.page';
import { TEST_DOCUMENTS_DIR } from '../fixtures/test-data';

test.describe('Journey 10: Inline Attachments @chat', () => {
  test.afterAll(async ({ browser }) => {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const chat = new ChatPage(page);
    await chat.goto();
    const newChatBtn = chat.newChatButton;
    if (await newChatBtn.isVisible({ timeout: 3_000 }).catch(() => false)) {
      await newChatBtn.click();
    }
    await ctx.close();
  });

  test('should open attachment menu', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    await chat.openAttachmentMenu();

    // Verify menu items are visible
    await expect(page.getByText(/upload files/i)).toBeVisible();
    await expect(page.getByText(/from your library/i)).toBeVisible();
  });

  test('should upload file via attachment menu', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // Click the "+" button to open menu
    await chat.openAttachmentMenu();

    // Click "Upload files"
    await page.getByText(/upload files/i).click();

    // Set the hidden file input
    const filePath = path.join(TEST_DOCUMENTS_DIR, 'sample-doc.txt');
    const fileInput = page.locator('input[type="file"]').first();
    await fileInput.setInputFiles(filePath);

    // Wait for an attachment status indicator to appear (testid-based)
    await expect(
      page.locator('[data-testid^="attachment-status-"]').first(),
    ).toBeVisible({ timeout: 10_000 });
  });

  test('should open library selector from attachment menu', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    await chat.openAttachmentMenu();
    await chat.openLibrarySelector();

    // Document selector modal should appear
    await expect(
      page.getByText(/select|sources|documents/i).first(),
    ).toBeVisible({ timeout: 5_000 });
  });

  test('should show paste URL option', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    await chat.openAttachmentMenu();

    await expect(page.getByText(/paste url/i)).toBeVisible();
  });

  test('should show web search toggle', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    await chat.openAttachmentMenu();

    await expect(page.getByText(/web search/i)).toBeVisible();
  });
});
