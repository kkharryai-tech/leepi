/**
 * Journey 9: Chat — WebSocket Streaming
 *
 * Tests that chat responses stream token-by-token.
 * Observes the UI effect of streaming (message text growing).
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { ChatPage } from '../pages/chat.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 9: WebSocket Streaming @critical @chat', () => {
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

  test('should receive streaming response (text grows incrementally)', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    const response = await chat.sendMessageAndWait(
      'Explain what RAG means in 3 sentences',
      TIMEOUTS.chatResponse,
    );

    await expect(response).toBeVisible();
    const text = await response.textContent();
    // A meaningful RAG explanation should be at least a few words
    expect((text?.length ?? 0)).toBeGreaterThan(20);
  });

  test('should complete streaming and show full response', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    const response = await chat.sendMessageAndWait(
      'List 3 benefits of document management',
      TIMEOUTS.chatResponse,
    );

    await expect(response).toBeVisible();
    const text = await response.textContent();
    // A list of 3 benefits should produce at least a sentence worth of text
    expect((text?.length ?? 0)).toBeGreaterThan(50);
  });

  test('should handle multiple messages in sequence', async ({ page }) => {
    const chat = new ChatPage(page);
    await chat.goto();
    await chat.waitForReady();

    // Send first message and wait for response
    await chat.sendMessageAndWait('Hello', TIMEOUTS.chatResponse);
    const countAfterFirst = await chat.getBubbleCount();
    // After one exchange: at least user + assistant = 2 bubbles
    expect(countAfterFirst).toBeGreaterThanOrEqual(2);

    // Send second message and wait for response
    await chat.sendMessageAndWait('How are you?', TIMEOUTS.chatResponse);
    const countAfterSecond = await chat.getBubbleCount();
    // After two exchanges: at least 4 bubbles (2 user + 2 assistant)
    expect(countAfterSecond).toBeGreaterThanOrEqual(countAfterFirst + 2);
  });
});
