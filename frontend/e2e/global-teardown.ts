/**
 * Playwright Global Teardown.
 *
 * Cleans up all test data created during the suite:
 * documents, chat sessions, custom workflows, share tokens.
 */

import { exec } from 'child_process';
import * as path from 'path';
import { readTestState, deleteTestState, DIRECT_API } from './fixtures/test-data';
import { E2EApiClient } from './helpers/api-client';

async function globalTeardown() {
  console.log('\n========================================');
  console.log('Leepi.ai E2E — Global Teardown');
  console.log('========================================\n');

  let state;
  try {
    state = readTestState();
  } catch {
    console.log('No test state found — skipping cleanup.');
    return;
  }

  const api = new E2EApiClient(DIRECT_API);

  try {
    await api.login(state.email, state.password);
  } catch (e) {
    console.warn(`Login for cleanup failed: ${e}. Skipping teardown.`);
    deleteTestState();
    return;
  }

  // Delete custom workflows
  try {
    const workflows = await api.listCustomWorkflows();
    for (const wf of workflows.items || []) {
      await api.deleteCustomWorkflow(wf.id);
      console.log(`  Deleted workflow: ${wf.id}`);
    }
  } catch (e) {
    console.warn(`Workflow cleanup: ${e}`);
  }

  // Delete chat sessions
  try {
    const sessions = await api.listChatSessions();
    for (const s of sessions.items || []) {
      await api.deleteChatSession(s.id);
      console.log(`  Deleted session: ${s.id}`);
    }
  } catch (e) {
    console.warn(`Session cleanup: ${e}`);
  }

  // Delete documents
  try {
    const docs = await api.listDocuments();
    for (const d of docs.items || []) {
      await api.deleteDocument(d.id);
      console.log(`  Deleted document: ${d.id}`);
    }
  } catch (e) {
    console.warn(`Document cleanup: ${e}`);
  }

  // Remove state file
  deleteTestState();

  // Auto-open Allure report (local only, not CI)
  if (!process.env.CI) {
    const resultsDir = path.resolve('allure-results');
    const reportDir = path.resolve('allure-report');
    console.log('Generating Allure report...');

    exec(
      `npx allure generate -o ${reportDir} ${resultsDir} && npx allure open ${reportDir}`,
      (err) => {
        if (err) {
          console.log(`\n  Allure report generation failed. Results saved to: ${resultsDir}`);
          console.log(`  Run manually: npx allure open allure-results\n`);
        }
      },
    );
  }

  console.log('\n========================================');
  console.log('Teardown Complete');
  console.log('========================================\n');
}

export default globalTeardown;
