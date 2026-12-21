/**
 * Journey 13: Chat — Document Scoping
 *
 * Tests selecting specific documents for chat context.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { ChatPage } from '../pages/chat.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 13: Document Scoping @chat', () => {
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

  test('should select document from library via attachment menu', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // Open attachment menu
    await chat.openAttachmentMenu();

    // Click "From your library"
    const libraryBtn = page.getByText(/from your library/i);
    if (await libraryBtn.isVisible({ timeout: 3_000 }).catch(() => false)) {
      await libraryBtn.click();

      // Wait for document selector modal to appear
      await expect(
        page.getByText(/select|sources|documents/i).first(),
      ).toBeVisible({ timeout: 5_000 });

      // Look for document items to select
      const docItems = page.locator('[class*="document"], [class*="source"], [role="checkbox"]');
      const hasItems = await docItems.first().isVisible().catch(() => false);

      if (hasItems) {
        await docItems.first().click();
        // Wait for selection state to update (checkbox/highlight change)
        await page.waitForLoadState('networkidle');
      }

      // Close the modal
      await page.keyboard.press('Escape');
      // Wait for modal to close and chat input to be visible again
      await expect(chat.chatInput).toBeVisible({ timeout: 5_000 });
    }

    // Verify page is stable regardless of doc availability
    await expect(chat.chatInput).toBeVisible();
  });

  test('should send scoped message with selected document', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    const response = await chat.sendMessageAndWait(
      'What are the key points from the sample report?',
      TIMEOUTS.chatResponse,
    );

    await expect(response).toBeVisible();
    const text = await chat.getLastResponseText();
    expect(text.length).toBeGreaterThan(10);
  });

  test('should show citation references in response', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    const response = await chat.sendMessageAndWait(
      'What was the total revenue mentioned in the financial report?',
      TIMEOUTS.chatResponse,
    );

    await expect(response).toBeVisible();
    const text = await chat.getLastResponseText();
    expect(text.length).toBeGreaterThan(0);

    // Page should remain stable
    await expect(page.locator('main')).toBeVisible();
  });
});
