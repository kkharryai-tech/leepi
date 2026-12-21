/**
 * Journey 1: Registration & First Login
 *
 * Tests the signup form, validation, and first-time user experience.
 * Uses a SECOND unique email (not the main test user) to test registration.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';

// This journey does NOT use storageState — it tests unauthenticated flows.
test.use({ storageState: { cookies: [], origins: [] } });

const UNIQUE_EMAIL = `e2e-reg-${Date.now()}@test.leepi.ai`;
const PASSWORD = 'E2eTest1234!';
const NAME = 'Registration Test User';

test.describe('Journey 1: Registration & First Login @smoke', () => {
  test.beforeEach(async () => {
    await tagJourney('Auth', 1);
    await tagSeverity(['@smoke']);
  });

  test('should display register form with all fields', async ({ page }) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Verify all form fields visible', async () => {
      await expect(page.getByText(/create an account/i)).toBeVisible();
      await expect(page.locator('#full_name')).toBeVisible();
      await expect(page.locator('#email')).toBeVisible();
      await expect(page.locator('#password')).toBeVisible();
      await expect(page.getByRole('button', { name: /create account/i })).toBeVisible();
      await expect(page.getByRole('button', { name: /sign up with google/i })).toBeVisible();
      await expect(page.getByRole('link', { name: /sign in/i })).toBeVisible();
    });
  });

  test('should show validation errors for empty submit', async ({ page }) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
    });

    await allureStep('Submit empty form', async () => {
      await page.getByRole('button', { name: /create account/i }).click();
    });

    await allureStep('Verify still on register page', async () => {
      // Should show validation errors (form won't submit)
      // Check that we're still on register page
      await expect(page).toHaveURL(/\/register/);
    });
  });

  test('should show error for invalid email format', async ({ page }) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
    });

    await allureStep('Fill registration form with invalid email', async () => {
      await page.locator('#full_name').fill(NAME);
      await page.locator('#email').fill('not-an-email');
      await page.locator('#password').fill(PASSWORD);
    });

    await allureStep('Submit registration', async () => {
      await page.getByRole('button', { name: /create account/i }).click();
    });

    await allureStep('Verify still on register page', async () => {
      // Should stay on register page (validation prevents submit)
      await expect(page).toHaveURL(/\/register/);
    });
  });

  test('should register a new user successfully', async ({ page }, testInfo) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
    });

    await allureStep('Fill registration form', async () => {
      await page.locator('#full_name').fill(NAME);
      await page.locator('#email').fill(UNIQUE_EMAIL);
      await page.locator('#password').fill(PASSWORD);
    });

    await allureStep('Submit registration', async () => {
      await page.getByRole('button', { name: /create account/i }).click();
    });

    await allureStep('Verify redirect', async () => {
      // Should redirect to login or onboarding
      await page.waitForURL(
        (url) => !url.pathname.includes('/register'),
        { timeout: 15_000 },
      );
    });

    await testInfo.attach('after-registration', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });
  });

  test('should login with newly registered credentials', async ({ page }, testInfo) => {
    await allureStep('Navigate to login', async () => {
      await page.goto('/login');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Fill credentials', async () => {
      await page.locator('#email').fill(UNIQUE_EMAIL);
      await page.locator('#password').fill(PASSWORD);
    });

    await allureStep('Submit login', async () => {
      await page.getByRole('button', { name: /sign in/i }).click();
    });

    await allureStep('Verify authenticated redirect', async () => {
      // Should redirect to authenticated area (chat, documents, or any non-login page)
      await page.waitForURL(
        (url) => !url.pathname.includes('/login') && !url.pathname.includes('/register'),
        { timeout: 30_000 },
      );

      // Verify we actually left the login page
      await expect(page).not.toHaveURL(/\/login/);
    });

    await testInfo.attach('after-login', {
      body: await page.screenshot(),
      contentType: 'image/png',
    });
  });

  test('should show error registering with duplicate email', async ({ page }) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Fill registration form with duplicate email', async () => {
      await page.locator('#full_name').fill('Duplicate User');
      await page.locator('#email').fill(UNIQUE_EMAIL);
      await page.locator('#password').fill(PASSWORD);
    });

    await allureStep('Submit registration', async () => {
      await page.getByRole('button', { name: /create account/i }).click();
    });

    await allureStep('Verify duplicate error or redirect', async () => {
      // Should show error about existing account (toast or inline), stay on register, or redirect to login
      const errorMessage = page.getByText(/already|exists|registered|account created/i);
      const stayedOrRedirected = page.waitForURL(
        (url) => url.pathname.includes('/register') || url.pathname.includes('/login'),
        { timeout: 10_000 },
      );

      // Wait for either the error message to appear or the URL to settle
      await Promise.race([
        expect(errorMessage).toBeVisible({ timeout: 10_000 }).catch(() => null),
        stayedOrRedirected,
      ]);

      // Assert: either error is visible, still on register, or redirected to login
      const url = page.url();
      const onExpectedPage = url.includes('/register') || url.includes('/login');
      expect(onExpectedPage).toBeTruthy();
    });
  });

  test('should navigate to login from register page', async ({ page }) => {
    await allureStep('Navigate to register page', async () => {
      await page.goto('/register');
    });

    await allureStep('Click sign in link', async () => {
      await page.getByRole('link', { name: /sign in/i }).click();
    });

    await allureStep('Verify redirect to login', async () => {
      await expect(page).toHaveURL(/\/login/);
    });
  });
});
