/**
 * Journey 8: Chat — Send & Receive
 *
 * Tests sending a message and getting an AI response.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';
import { ChatPage } from '../pages/chat.page';
import { TIMEOUTS } from '../fixtures/test-data';

test.describe('Journey 8: Chat Send & Receive @critical @chat', () => {
  test.beforeEach(async () => {
    await tagJourney('Chat', 8);
    await tagSeverity(['@critical']);
  });

  test.afterAll(async ({ browser }) => {
    const ctx = await browser.newContext();
    const page = await ctx.newPage();
    const chat = new ChatPage(page);
    await chat.goto();
    // Start a fresh session so leftover messages don't bleed into other suites
    const newChatBtn = chat.newChatButton;
    if (await newChatBtn.isVisible({ timeout: 3_000 }).catch(() => false)) {
      await newChatBtn.click();
    }
    await ctx.close();
  });

  test('should display chat interface with input', async ({ page }) => {
    await allureStep('Navigate to chat', async () => {
      const chat = new ChatPage(page);
      await chat.goto();
      await chat.waitForReady();
    });
  });

  test('should type in chat input', async ({ page }) => {
    const chat = new ChatPage(page);

    await allureStep('Navigate to chat', async () => {
      await chat.goto();
      await chat.waitForReady();
    });

    await allureStep('Type in chat input and verify', async () => {
      await chat.chatInput.fill('Test message');
      const value = await chat.chatInput.inputValue();
      expect(value).toBe('Test message');
    });
  });

  test('should send a message and receive AI response', async ({ page }, testInfo) => {
    const chat = new ChatPage(page);

    await allureStep('Navigate to chat', async () => {
      await chat.goto();
      await chat.waitForReady();
    });

    const response = await allureStep('Send question', async () => {
      return chat.sendMessageAndWait(
        'What is the main topic of the documents?',
        TIMEOUTS.chatResponse,
      );
    });

    await allureStep('Wait for AI response', async () => {
      await expect(response).toBeVisible();
    });

    await allureStep('Verify response content', async () => {
      const text = await chat.getLastResponseText();
      expect(text.length).toBeGreaterThan(10);
    });

    await testInfo.attach('after-ai-response', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });
  });

  test('should display user message bubble', async ({ page }) => {
    const chat = new ChatPage(page);

    await allureStep('Navigate to chat', async () => {
      await chat.goto();
      await chat.waitForReady();
    });

    await allureStep('Send message', async () => {
      await chat.sendMessage('Hello, this is a test message');
    });

    await allureStep('Verify message bubble visible', async () => {
      // Wait for at least one message bubble to appear (user message)
      await expect(chat.messageBubbles.first()).toBeVisible({ timeout: 10_000 });

      const count = await chat.getBubbleCount();
      expect(count).toBeGreaterThanOrEqual(1);
    });
  });

  test('should not crash on page reload during chat', async ({ page }) => {
    const chat = new ChatPage(page);

    await allureStep('Navigate to chat', async () => {
      await chat.goto();
    });

    await allureStep('Reload page and verify stability', async () => {
      await page.reload();
      await page.waitForLoadState('domcontentloaded');
      await chat.waitForReady();
    });
  });
});
