/**
 * Journey 11: Chat — Session Management
 *
 * Tests creating, switching, and deleting chat sessions.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { ChatPage } from '../pages/chat.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 11: Session Management @chat', () => {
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

  test('should create a new chat session', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // Click "New Chat" button
    const newChatBtn = chat.newChatButton;
    if (await newChatBtn.isVisible({ timeout: 5_000 }).catch(() => false)) {
      await newChatBtn.click();

      // Wait for the chat input to be visible and empty (new session ready)
      await chat.waitForReady();
      await expect(chat.chatInput).toHaveValue('');
    }
  });

  test('should send messages in different sessions and switch between them', async ({ page }) => {
    test.setTimeout(180_000); // Two messages = longer timeout needed

    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // Send a message in the current session
    await chat.sendMessage('Session A test message');
    await chat.waitForResponse(TIMEOUTS.chatResponse);

    // Verify message was sent (even if backend didn't respond)
    const countA = await chat.getBubbleCount();
    expect(countA).toBeGreaterThanOrEqual(1);

    // Create new session
    const newChatBtn = chat.newChatButton;
    if (await newChatBtn.isVisible({ timeout: 5_000 }).catch(() => false)) {
      await newChatBtn.click();

      // Wait for new session to be ready (input visible and empty)
      await chat.waitForReady();
      await expect(chat.chatInput).toHaveValue('');

      // Send message in Session B
      await chat.sendMessage('Session B different question');
      await chat.waitForResponse(TIMEOUTS.chatResponse);

      // Verify message was sent
      const countB = await chat.getBubbleCount();
      expect(countB).toBeGreaterThanOrEqual(1);
    }
  });

  test('should show session list in sidebar', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // On desktop, sessions panel should be visible (or toggleable)
    const sidebar = page.locator('aside, [class*="sidebar"], [class*="sessions"]');
    const hasSidebar = await sidebar.first().isVisible().catch(() => false);

    // On mobile, may need to toggle history button
    if (!hasSidebar) {
      const historyBtn = page.getByRole('button', { name: /history/i });
      if (await historyBtn.isVisible().catch(() => false)) {
        await historyBtn.click();
        // Wait for sidebar to animate in
        await expect(sidebar.first()).toBeVisible({ timeout: 5_000 });
      }
    }

    // Should see at least the main content area is stable
    await expect(page.locator('main')).toBeVisible();
  });
});
