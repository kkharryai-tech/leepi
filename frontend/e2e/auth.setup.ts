/**
 * Playwright "setup" project.
 *
 * Logs in via the UI and saves storageState (httpOnly cookies + localStorage)
 * so all journey specs skip login.
 */

import { test as setup, expect } from '@playwright/test';
import { readTestState, STORAGE_STATE } from './fixtures/test-data';

setup('authenticate via UI', async ({ page }) => {
  const state = readTestState();

  // Navigate to login
  await page.goto('/login');
  await page.waitForLoadState('domcontentloaded');

  // Fill credentials
  await page.locator('#email').fill(state.email);
  await page.locator('#password').fill(state.password);

  // Submit
  await page.getByRole('button', { name: /sign in/i }).click();

  // Wait for redirect away from /login
  await page.waitForURL(
    (url) => !url.pathname.includes('/login'),
    { timeout: 30_000 },
  );

  // Verify auth state in localStorage (Zustand persist)
  const isAuth = await page.evaluate(() => {
    const stored = localStorage.getItem('auth-storage');
    if (!stored) return false;
    try {
      return JSON.parse(stored)?.state?.isAuthenticated === true;
    } catch {
      return false;
    }
  });
  expect(isAuth).toBe(true);

  // Save storageState for all other projects
  await page.context().storageState({ path: STORAGE_STATE });
});
