/**
 * Journey 4: Password Reset Flow
 *
 * Tests the forgot-password form and success state.
 */

import { test, expect } from '../fixtures/e2e-fixtures';

test.use({ storageState: { cookies: [], origins: [] } });

test.describe('Journey 4: Password Reset @smoke', () => {
  test('should display forgot password form', async ({ page }) => {
    await page.goto('/forgot-password');
    await page.waitForLoadState('domcontentloaded');

    await expect(page.getByText(/reset your password/i)).toBeVisible();
    await expect(page.locator('#email')).toBeVisible();
    await expect(page.getByRole('button', { name: /send reset link/i })).toBeVisible();
  });

  test('should submit email and show success message', async ({ page }) => {
    await page.goto('/forgot-password');

    await page.locator('#email').fill('test@example.com');
    await page.getByRole('button', { name: /send reset link/i }).click();

    // Should show "Check your email" confirmation
    await expect(
      page.getByText(/check your email/i),
    ).toBeVisible({ timeout: 10_000 });
  });

  test('should navigate back to login from success screen', async ({ page }) => {
    await page.goto('/forgot-password');

    await page.locator('#email').fill('test@example.com');
    await page.getByRole('button', { name: /send reset link/i }).click();

    // Wait for success screen to appear
    await expect(page.getByText(/check your email/i)).toBeVisible({ timeout: 10_000 });

    // Click "Back to sign in" — both link and button may exist, use .first()
    const backButton = page.getByRole('link', { name: /back to sign in/i })
      .or(page.getByRole('button', { name: /back to sign in/i }));
    await expect(backButton.first()).toBeVisible({ timeout: 5_000 });
    await backButton.first().click();
    await expect(page).toHaveURL(/\/login/);
  });

  test('should navigate to forgot password from login page', async ({ page }) => {
    await page.goto('/login');

    await page.getByRole('link', { name: /forgot password/i }).click();
    await expect(page).toHaveURL(/\/forgot-password/);
  });

  test('should show validation for empty email', async ({ page }) => {
    await page.goto('/forgot-password');

    await page.getByRole('button', { name: /send reset link/i }).click();

    // Should stay on the same page (validation prevents submit)
    await expect(page).toHaveURL(/\/forgot-password/);
  });
});
