/**
 * Playwright Global Setup.
 *
 * 1. Waits for the backend to be healthy.
 * 2. Registers a fresh test user via the API.
 * 3. Writes credentials to .test-state.json for auth.setup.ts.
 */

import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';
import {
  BACKEND_URL,
  DIRECT_API,
  DEFAULT_EMAIL,
  DEFAULT_PASSWORD,
  DEFAULT_NAME,
  writeTestState,
} from './fixtures/test-data';
import { writeAllureEnvironment } from './allure-env';

async function globalSetup() {
  console.log('\n========================================');
  console.log('Leepi.ai E2E — Global Setup');
  console.log(`Environment: ${process.env.E2E_ENV || 'local'}`);
  console.log(`Backend: ${BACKEND_URL}`);
  console.log('========================================\n');

  // 1. Health check
  console.log('Checking backend health...');
  let healthy = false;
  for (let i = 0; i < 30; i++) {
    try {
      const res = await fetch(`${BACKEND_URL}/health`);
      if (res.ok) {
        healthy = true;
        break;
      }
    } catch {
      // Not ready yet
    }
    console.log(`  Waiting for backend... (${i + 1}/30)`);
    await new Promise((r) => setTimeout(r, 2000));
  }
  if (!healthy) {
    throw new Error(
      'Backend is not reachable. Start the backend before running E2E tests.',
    );
  }
  console.log('Backend is healthy.\n');

  // 2. Register test user
  console.log(`Registering test user: ${DEFAULT_EMAIL}`);
  const res = await fetch(`${DIRECT_API}/auth/register`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      email: DEFAULT_EMAIL,
      password: DEFAULT_PASSWORD,
      full_name: DEFAULT_NAME,
    }),
  });

  if (res.status === 201 || res.status === 200) {
    console.log('Test user registered successfully.');
  } else if (res.status === 409 || res.status === 400) {
    console.log('Test user may already exist — continuing.');
  } else {
    const body = await res.text();
    throw new Error(`Registration failed: ${res.status} — ${body}`);
  }

  // 3. Save state
  writeTestState({
    email: DEFAULT_EMAIL,
    password: DEFAULT_PASSWORD,
    name: DEFAULT_NAME,
    timestamp: Date.now(),
  });

  // 4. Write Allure environment + categories
  const allureResultsDir = 'allure-results';
  writeAllureEnvironment(allureResultsDir);
  const __filename = fileURLToPath(import.meta.url);
  const __dirname = path.dirname(__filename);
  fs.copyFileSync(
    path.join(__dirname, 'allure-categories.json'),
    path.join(allureResultsDir, 'categories.json'),
  );
  console.log('Allure environment + categories written.\n');

  console.log('\n========================================');
  console.log('Global Setup Complete');
  console.log(`Test user: ${DEFAULT_EMAIL}`);
  console.log('========================================\n');
}

export default globalSetup;
