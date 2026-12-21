/**
 * Journey 2: Login & Session Persistence
 *
 * Tests session persistence after reload, logout flow, and auth guards.
 * Uses the pre-authenticated storageState from setup.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { TopNavPage } from '../pages/topnav.page';

test.describe('Journey 2: Login & Session Persistence @smoke', () => {
  test('should stay authenticated after page reload', async ({ page }) => {
    await page.goto('/chat');
    await page.waitForLoadState('domcontentloaded');

    // Should NOT redirect to login
    await expect(page).not.toHaveURL(/\/login/);

    // Reload and check again
    await page.reload();
    await page.waitForLoadState('domcontentloaded');
    await expect(page).not.toHaveURL(/\/login/);

    // Main content should be visible
    await expect(page.locator('main')).toBeVisible();
  });

  test('should access protected routes without redirect', async ({ page }) => {
    // Documents
    await page.goto('/documents');
    await page.waitForLoadState('domcontentloaded');
    await expect(page).not.toHaveURL(/\/login/);

    // Studio (was Workflows)
    await page.goto('/studio');
    await page.waitForLoadState('domcontentloaded');
    await expect(page).not.toHaveURL(/\/login/);

    // Settings
    await page.goto('/settings');
    await page.waitForLoadState('domcontentloaded');
    await expect(page).not.toHaveURL(/\/login/);
  });

  test('should redirect to login when cookies are cleared', async ({ page }) => {
    // First load a page to have a context for localStorage.clear()
    await page.goto('/chat');
    await page.waitForLoadState('domcontentloaded');

    // Clear all auth state
    await page.context().clearCookies();
    await page.evaluate(() => localStorage.clear()).catch(() => {});

    // Try to access protected route — the app will attempt silent refresh and fail
    await page.goto('/documents');
    await page.waitForLoadState('networkidle');

    // Should redirect to login, lander, or show unauthenticated state
    // Wait for the app to process the cleared auth and redirect
    await expect(async () => {
      const url = page.url();
      const isUnauthed = url.includes('/login') || url.includes('/lander')
        || url.includes('/register') || url.endsWith('/');
      const notProtected = !url.includes('/documents') && !url.includes('/chat')
        && !url.includes('/studio') && !url.includes('/settings');
      expect(isUnauthed || notProtected).toBeTruthy();
    }).toPass({ timeout: 10_000 });
  });

  test('should logout and redirect to login', async ({ page }) => {
    await page.goto('/chat');
    await page.waitForLoadState('domcontentloaded');

    // Use TopNav page object for reliable logout
    const topNav = new TopNavPage(page);
    await topNav.logout();

    await expect(page).toHaveURL(/\/login/);
  });
});
