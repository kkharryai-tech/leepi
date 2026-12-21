/**
 * Typed API client for E2E test backend calls.
 *
 * Uses native fetch() with cookie forwarding for auth.
 * All methods hit the direct backend URL (not the Next.js proxy).
 */

import * as fs from 'fs';
import * as path from 'path';
import * as crypto from 'crypto';
import { DIRECT_API, TEST_DOCUMENTS_DIR } from '../fixtures/test-data';

/** Default fetch timeout: 30 seconds. */
const FETCH_TIMEOUT = 30_000;

export class E2EApiClient {
  private cookies: string = '';

  constructor(private baseUrl: string = DIRECT_API) {}

  // -----------------------------------------------------------------------
  // Auth
  // -----------------------------------------------------------------------

  async register(
    email: string,
    password: string,
    fullName: string,
  ): Promise<{ id: string; email: string }> {
    const res = await fetch(`${this.baseUrl}/auth/register`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password, full_name: fullName }),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (res.status === 201 || res.status === 200) {
      return res.json();
    }
    if (res.status === 409) {
      // User already exists — acceptable for E2E
      return { id: '', email };
    }
    const body = await res.text();
    throw new Error(`Register failed: ${res.status} ${body}`);
  }

  async login(email: string, password: string): Promise<void> {
    const res = await fetch(`${this.baseUrl}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
      redirect: 'manual',
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok && res.status !== 302) {
      const body = await res.text();
      throw new Error(`Login failed: ${res.status} ${body}`);
    }
    // Extract Set-Cookie headers
    const setCookies = res.headers.getSetCookie?.() ?? [];
    this.cookies = setCookies
      .map((c) => c.split(';')[0])
      .join('; ');
  }

  // -----------------------------------------------------------------------
  // Documents
  // -----------------------------------------------------------------------

  async uploadDocument(fileName: string): Promise<{ id: string; status: string }> {
    const filePath = path.join(TEST_DOCUMENTS_DIR, fileName);
    const fileContent = fs.readFileSync(filePath);

    // Append unique suffix so each E2E run produces a different SHA-256 hash,
    // preventing 422 dedup collisions from prior runs that didn't clean up.
    const uniqueSuffix = `\n<!-- e2e-run-${Date.now()}-${crypto.randomUUID()} -->`;
    const uniqueContent = Buffer.concat([fileContent, Buffer.from(uniqueSuffix)]);
    const blob = new Blob([uniqueContent], { type: 'application/octet-stream' });

    const formData = new FormData();
    formData.append('file', blob, fileName);

    const res = await fetch(`${this.baseUrl}/documents/`, {
      method: 'POST',
      headers: this.authHeaders(),
      body: formData,
      signal: AbortSignal.timeout(60_000), // uploads may take longer
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Upload failed: ${res.status} ${body}`);
    }
    return res.json();
  }

  async getDocumentStatus(docId: string): Promise<string> {
    const res = await fetch(`${this.baseUrl}/documents/${docId}`, {
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`Get doc failed: ${res.status}`);
    const data = await res.json();
    return data.status;
  }

  async listDocuments(): Promise<{ items: any[]; total: number }> {
    const res = await fetch(`${this.baseUrl}/documents/?page=1&page_size=50`, {
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`List docs failed: ${res.status}`);
    return res.json();
  }

  async deleteDocument(docId: string): Promise<void> {
    await fetch(`${this.baseUrl}/documents/${docId}`, {
      method: 'DELETE',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
  }

  // -----------------------------------------------------------------------
  // Chat
  // -----------------------------------------------------------------------

  async createChatSession(title?: string): Promise<{ id: string }> {
    const res = await fetch(`${this.baseUrl}/chat/sessions`, {
      method: 'POST',
      headers: { ...this.authHeaders(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: title || 'E2E Test Session' }),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Create session failed: ${res.status} ${body}`);
    }
    return res.json();
  }

  async listChatSessions(): Promise<{ items: any[]; total: number }> {
    const res = await fetch(`${this.baseUrl}/chat/sessions?page=1&page_size=50`, {
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`List sessions failed: ${res.status}`);
    return res.json();
  }

  async deleteChatSession(sessionId: string): Promise<void> {
    await fetch(`${this.baseUrl}/chat/sessions/${sessionId}`, {
      method: 'DELETE',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
  }

  // -----------------------------------------------------------------------
  // Workflows
  // -----------------------------------------------------------------------

  async generateAndRun(
    prompt: string,
    documentIds: string[] = [],
  ): Promise<{ execution_id: string; custom_workflow_id: string }> {
    const res = await fetch(`${this.baseUrl}/workflows/generate-and-run`, {
      method: 'POST',
      headers: { ...this.authHeaders(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, document_ids: documentIds }),
      signal: AbortSignal.timeout(60_000), // generation can be slow
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Generate-and-run failed: ${res.status} ${body}`);
    }
    return res.json();
  }

  async getExecution(execId: string): Promise<{
    status: string;
    structured_json?: any;
    results?: any;
  }> {
    const res = await fetch(`${this.baseUrl}/workflows/executions/${execId}`, {
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`Get execution failed: ${res.status}`);
    return res.json();
  }

  async listCustomWorkflows(): Promise<{ items: any[]; total: number }> {
    const res = await fetch(`${this.baseUrl}/workflows/custom?slim=true&page=1&page_size=50`, {
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`List custom workflows failed: ${res.status}`);
    return res.json();
  }

  async deleteCustomWorkflow(workflowId: string): Promise<void> {
    await fetch(`${this.baseUrl}/workflows/custom/${workflowId}`, {
      method: 'DELETE',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
  }

  // -----------------------------------------------------------------------
  // Sharing
  // -----------------------------------------------------------------------

  async shareWorkflow(execId: string): Promise<{ share_token: string; share_url: string }> {
    const res = await fetch(`${this.baseUrl}/workflows/executions/${execId}/share`, {
      method: 'POST',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`Share workflow failed: ${res.status}`);
    return res.json();
  }

  async revokeWorkflowShare(execId: string): Promise<void> {
    await fetch(`${this.baseUrl}/workflows/executions/${execId}/share`, {
      method: 'DELETE',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
  }

  async shareChatSession(sessionId: string): Promise<{ share_token: string; share_url: string }> {
    const res = await fetch(`${this.baseUrl}/chat/sessions/${sessionId}/share`, {
      method: 'POST',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
    if (!res.ok) throw new Error(`Share chat failed: ${res.status}`);
    return res.json();
  }

  async revokeChatShare(sessionId: string): Promise<void> {
    await fetch(`${this.baseUrl}/chat/sessions/${sessionId}/share`, {
      method: 'DELETE',
      headers: this.authHeaders(),
      signal: AbortSignal.timeout(FETCH_TIMEOUT),
    });
  }

  // -----------------------------------------------------------------------
  // Internal
  // -----------------------------------------------------------------------

  private authHeaders(): Record<string, string> {
    return this.cookies ? { Cookie: this.cookies } : {};
  }
}
