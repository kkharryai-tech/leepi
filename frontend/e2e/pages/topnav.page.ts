/**
 * Page Object for the TopNav user menu.
 *
 * Replaces fragile avatar-initial regex selectors with data-testid locators.
 */

import { type Page, type Locator, expect } from '@playwright/test';

export class TopNavPage {
  readonly page: Page;
  readonly menuTrigger: Locator;
  readonly settingsItem: Locator;
  readonly logoutItem: Locator;

  constructor(page: Page) {
    this.page = page;
    this.menuTrigger = page.locator('[data-testid="user-menu-trigger"]');
    this.settingsItem = page.locator('[data-testid="menu-item-settings"]');
    this.logoutItem = page.locator('[data-testid="menu-item-logout"]');
  }

  /** Open the user dropdown menu. */
  async openUserMenu() {
    await this.menuTrigger.click();
    // Wait for dropdown content to appear — use .first() since both items may be visible
    await expect(this.settingsItem).toBeVisible({ timeout: 5_000 });
  }

  /** Navigate to Settings via user menu. */
  async goToSettings() {
    await this.openUserMenu();
    await this.settingsItem.click();
    await expect(this.page).toHaveURL(/\/settings/, { timeout: 10_000 });
  }

  /** Logout via user menu. */
  async logout() {
    await this.openUserMenu();
    await this.logoutItem.click();
    await expect(this.page).toHaveURL(/\/login/, { timeout: 10_000 });
  }
}
