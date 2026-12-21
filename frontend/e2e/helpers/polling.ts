/**
 * Polling utilities for async E2E operations.
 */

import type { E2EApiClient } from './api-client';
import { TIMEOUTS } from '../fixtures/test-data';

/**
 * Poll a condition until it returns true, with exponential backoff + jitter.
 */
export async function pollUntil(
  condition: () => Promise<boolean>,
  opts: { timeout: number; interval: number; label: string },
): Promise<void> {
  const deadline = Date.now() + opts.timeout;
  let attempt = 0;
  let currentInterval = opts.interval;

  while (Date.now() < deadline) {
    attempt++;
    const result = await condition();
    if (result) return;

    const remaining = deadline - Date.now();
    if (remaining <= 0) break;

    // Exponential backoff: multiply by 1.5, cap at 10s
    const backoff = Math.min(currentInterval, 10_000);
    // Add jitter: 0-500ms random
    const jitter = Math.floor(Math.random() * 500);
    const delay = Math.min(backoff + jitter, remaining);

    await new Promise((r) => setTimeout(r, delay));

    // Increase interval for next attempt (1.5x exponential)
    currentInterval = Math.min(currentInterval * 1.5, 10_000);
  }

  throw new Error(
    `pollUntil("${opts.label}") timed out after ${opts.timeout}ms (${attempt} attempts)`,
  );
}

/**
 * Wait for a document to reach COMPLETED status via API polling.
 */
export async function waitForDocumentReady(
  api: E2EApiClient,
  docId: string,
  timeout = TIMEOUTS.docProcessing,
): Promise<void> {
  await pollUntil(
    async () => {
      const status = await api.getDocumentStatus(docId);
      if (status === 'FAILED') throw new Error(`Document ${docId} processing FAILED`);
      return status === 'COMPLETED';
    },
    { timeout, interval: TIMEOUTS.pollInterval, label: `doc-ready:${docId}` },
  );
}

/**
 * Wait for a workflow execution to reach a terminal status.
 * Returns the final execution data.
 */
export async function waitForExecution(
  api: E2EApiClient,
  execId: string,
  timeout = TIMEOUTS.workflowExecution,
): Promise<{ status: string; structured_json?: any; results?: any }> {
  let lastData: any = null;

  await pollUntil(
    async () => {
      lastData = await api.getExecution(execId);
      const terminal = ['COMPLETED', 'FAILED', 'CANCELLED'];
      return terminal.includes(lastData.status?.toUpperCase());
    },
    { timeout, interval: TIMEOUTS.pollInterval, label: `execution:${execId}` },
  );

  if (!lastData) throw new Error(`No execution data for ${execId}`);
  if (lastData.status?.toUpperCase() === 'FAILED') {
    throw new Error(`Execution ${execId} FAILED`);
  }

  return lastData;
}
