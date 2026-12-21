/**
 * Page Object for the Chat page (/chat).
 */

import { type Page, type Locator, expect } from '@playwright/test';
import { TIMEOUTS } from '../fixtures/test-data';

export class ChatPage {
  readonly page: Page;
  readonly chatInput: Locator;
  readonly sendButton: Locator;
  readonly attachButton: Locator;
  readonly newChatButton: Locator;
  readonly messageBubbles: Locator;
  readonly shareButton: Locator;
  readonly feedbackThumbsUp: Locator;
  readonly feedbackThumbsDown: Locator;
  readonly noResultsBanner: Locator;
  readonly copyLinkButton: Locator;

  constructor(page: Page) {
    this.page = page;
    this.chatInput = page.locator('textarea').first();
    this.sendButton = page.locator('button[type="submit"]').first();
    this.attachButton = page.getByRole('button', { name: /attach files or sources/i });
    this.newChatButton = page.getByRole('button', { name: /new chat/i });
    this.messageBubbles = page.locator('[data-testid="message-bubble"]');
    this.shareButton = page.locator('[data-testid="share-button"]');
    this.feedbackThumbsUp = page.locator('[data-testid="feedback-thumbs-up"]');
    this.feedbackThumbsDown = page.locator('[data-testid="feedback-thumbs-down"]');
    this.noResultsBanner = page.locator('[data-testid="no-results-banner"]');
    this.copyLinkButton = page.locator('[data-testid="copy-link-button"]');
  }

  async goto() {
    await this.page.goto('/chat');
    await this.page.waitForLoadState('domcontentloaded');
  }

  /** Wait for chat page to be ready (input visible). */
  async waitForReady() {
    await expect(this.chatInput).toBeVisible({ timeout: 15_000 });
  }

  async sendMessage(text: string) {
    await this.chatInput.fill(text);
    await this.chatInput.press('Enter');
  }

  /**
   * Send a message and wait for the assistant to reply.
   * Returns the last message bubble locator.
   */
  async sendMessageAndWait(text: string, timeout = TIMEOUTS.chatResponse): Promise<Locator> {
    const beforeCount = await this.messageBubbles.count();
    await this.sendMessage(text);
    // Wait for at least 2 new bubbles (user + assistant)
    await expect(this.messageBubbles).toHaveCount(beforeCount + 2, { timeout });
    return this.messageBubbles.last();
  }

  /**
   * Wait for the assistant to reply. Returns the last message bubble locator,
   * or null if the backend failed (e.g. "Failed to send message" error).
   */
  async waitForResponse(timeout = TIMEOUTS.chatResponse): Promise<Locator | null> {
    try {
      await this.page.waitForFunction(
        (selector) => document.querySelectorAll(selector).length >= 2,
        '[data-testid="message-bubble"]',
        { timeout },
      );
      // Wait for the last bubble to be visible and have content
      await expect(this.messageBubbles.last()).toBeVisible({ timeout: 5_000 });
      return this.messageBubbles.last();
    } catch {
      // Backend may have failed — check for error toast or partial state
      const count = await this.messageBubbles.count();
      if (count >= 2) {
        return this.messageBubbles.last();
      }
      return null; // No response from backend
    }
  }

  async getLastResponseText(): Promise<string> {
    const last = this.messageBubbles.last();
    return (await last.textContent()) ?? '';
  }

  async getBubbleCount(): Promise<number> {
    return this.messageBubbles.count();
  }

  /** Open the "+" attachment menu popover. */
  async openAttachmentMenu() {
    await this.attachButton.click();
    // Wait for popover content to appear
    await expect(this.page.getByText(/upload files|add new/i).first()).toBeVisible({ timeout: 5_000 });
  }

  /** Click "From your library" in the attachment menu. */
  async openLibrarySelector() {
    await this.page.getByRole('button', { name: /from your library/i }).click();
  }

  /** Check if a Sonner error toast is visible. */
  async hasErrorToast(): Promise<boolean> {
    return this.page.locator('[data-sonner-toast][data-type="error"]').isVisible({ timeout: 3_000 }).catch(() => false);
  }
}
