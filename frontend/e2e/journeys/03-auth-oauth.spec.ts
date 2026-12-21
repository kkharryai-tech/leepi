/**
 * Journey 3: Google OAuth Flow
 *
 * Verifies the OAuth button is present and initiates the redirect.
 * Cannot complete full OAuth (requires real Google consent).
 */

import { test, expect } from '../fixtures/e2e-fixtures';

test.use({ storageState: { cookies: [], origins: [] } });

test.describe('Journey 3: Google OAuth @smoke', () => {
  test('should display Google sign-in button on login page', async ({ page }) => {
    await page.goto('/login');
    await page.waitForLoadState('domcontentloaded');

    const googleBtn = page.getByRole('button', { name: /continue with google/i });
    await expect(googleBtn).toBeVisible();
  });

  test('should display Google sign-up button on register page', async ({ page }) => {
    await page.goto('/register');
    await page.waitForLoadState('domcontentloaded');

    const googleBtn = page.getByRole('button', { name: /sign up with google/i });
    await expect(googleBtn).toBeVisible();
  });

  test('should initiate OAuth redirect when Google button clicked', async ({ page }) => {
    await page.goto('/login');
    await page.waitForLoadState('domcontentloaded');

    // Set up request listener BEFORE clicking — waitForRequest starts listening immediately
    const authRequestPromise = page.waitForRequest(
      (req) => req.url().includes('/auth/oauth/google/authorize'),
      { timeout: 10_000 },
    );

    const googleBtn = page.getByRole('button', { name: /continue with google/i });
    await googleBtn.click();

    // Wait for the OAuth authorize request — this MUST fire, not silently pass
    const authRequest = await authRequestPromise;
    expect(authRequest.url()).toContain('/auth/oauth/google/authorize');
  });
});
