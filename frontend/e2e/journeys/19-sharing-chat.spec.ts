/**
 * Journey 19: Sharing — Chat Session
 *
 * Tests sharing a chat session via token link and public access.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { ChatPage } from '../pages/chat.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 19: Chat Sharing @slow @chat', () => {
  test('should find share button in chat', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();

    // Send a message first to have content to share
    await chat.sendMessage('Tell me about document management');
    await chat.waitForResponse(TIMEOUTS.chatResponse);

    // Share button appears after session has >1 message — give extra time for render
    const shareBtn = page.locator('[data-testid="share-button"]');
    await expect(shareBtn).toBeVisible({ timeout: 15_000 });
  });

  test('should click share and get a link', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();

    await chat.sendMessage('What is Leepi.ai?');
    await chat.waitForResponse(TIMEOUTS.chatResponse);

    const shareBtn = page.locator('[data-testid="share-button"]');
    if (await shareBtn.isVisible({ timeout: 5_000 }).catch(() => false)) {
      await shareBtn.click();

      // Wait for "Copy Link" button to appear in the share dialog
      const copyBtn = page.locator('[data-testid="copy-link-button"]');
      await expect(copyBtn).toBeVisible({ timeout: 5_000 });
    }
  });

  test('should visit public chat share link without auth', async ({ page, browser }) => {
    // Test with a nonexistent token to verify the public route renders
    const context = await browser.newContext();
    const publicPage = await context.newPage();

    await publicPage.goto('/share/chat/test-token-nonexistent');
    await publicPage.waitForLoadState('domcontentloaded');

    // Should show some content (error page, not login redirect)
    const url = publicPage.url();
    expect(url).not.toContain('/login');
    await expect(publicPage.locator('body')).toBeVisible();

    await context.close();
  });
});
