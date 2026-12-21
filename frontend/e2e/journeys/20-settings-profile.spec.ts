/**
 * Journey 20: Settings & Profile
 *
 * Tests settings page navigation, profile display, and tab switching.
 */

import { test, expect } from '../fixtures/e2e-fixtures';
import { allureStep, tagJourney, tagSeverity } from '../helpers/allure-helpers';
import { readTestState } from '../fixtures/test-data';
import { TopNavPage } from '../pages/topnav.page';

test.describe('Journey 20: Settings & Profile @smoke', () => {
  test.beforeEach(async () => {
    await tagJourney('Settings', 20);
    await tagSeverity(['@smoke']);
  });

  test('should navigate to settings page', async ({ page }) => {
    await allureStep('Navigate to settings', async () => {
      await page.goto('/settings');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Verify settings heading visible', async () => {
      await expect(page.getByRole('heading', { name: /settings/i })).toBeVisible({ timeout: 10_000 });
    });
  });

  test('should display Profile tab with user info', async ({ page }) => {
    await allureStep('Navigate to settings', async () => {
      await page.goto('/settings');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Verify profile tab', async () => {
      // Profile tab should be active by default
      const profileBtn = page.getByRole('button', { name: /profile/i });
      await expect(profileBtn).toBeVisible();
    });

    await allureStep('Verify user info', async () => {
      // Should see user email somewhere on the page — as text or in an input field
      const state = readTestState();
      const emailText = page.getByText(state.email);
      const emailInput = page.locator(`input[value="${state.email}"]`);

      await expect(emailText.or(emailInput)).toBeVisible({ timeout: 10_000 });
    });
  });

  test('should switch to Appearance tab', async ({ page }) => {
    await allureStep('Navigate to settings', async () => {
      await page.goto('/settings');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Click Appearance tab', async () => {
      const appearanceBtn = page.getByRole('button', { name: /appearance/i });
      await expect(appearanceBtn).toBeVisible({ timeout: 5_000 });
      await appearanceBtn.click();
    });

    await allureStep('Verify theme content visible', async () => {
      // Should see theme-related content
      await expect(
        page.getByText(/theme|dark|light/i).first()
      ).toBeVisible({ timeout: 5_000 });
    });
  });

  test('should switch to Apps tab', async ({ page }) => {
    await allureStep('Navigate to settings', async () => {
      await page.goto('/settings');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Click Apps tab', async () => {
      const appsBtn = page.getByRole('button', { name: /apps/i });
      await expect(appsBtn).toBeVisible({ timeout: 5_000 });
      await appsBtn.click();
    });

    await allureStep('Verify connected apps content visible', async () => {
      // Should see connected apps content
      await expect(
        page.getByText(/connect|google drive|notion|slack/i).first()
      ).toBeVisible({ timeout: 5_000 });
    });
  });

  test('should navigate to settings via TopNav', async ({ page }) => {
    await allureStep('Navigate to chat page', async () => {
      await page.goto('/chat');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Click settings in TopNav', async () => {
      const topNav = new TopNavPage(page);
      await topNav.goToSettings();
    });

    await allureStep('Verify settings URL', async () => {
      await expect(page).toHaveURL(/\/settings/);
    });
  });

  test('should not crash on settings reload', async ({ page }) => {
    await allureStep('Navigate to settings', async () => {
      await page.goto('/settings');
      await page.waitForLoadState('domcontentloaded');
    });

    await allureStep('Reload and verify stability', async () => {
      await page.reload();
      await page.waitForLoadState('domcontentloaded');
      await expect(page.locator('main')).toBeVisible();
    });
  });
});
