import type { AnswerResponse, IndexResponse, PageRecord, UploadResponse } from './types';

export async function createSession(): Promise<string> {
  const response = await fetch('/api/sessions', { method: 'POST' });
  if (!response.ok) throw new Error('Could not create upload session.');
  const payload = await response.json();
  return payload.upload_session_id;
}

export async function loadDemoSession(): Promise<UploadResponse> {
  const response = await fetch('/api/demo/sample-session', { method: 'POST' });
  if (!response.ok) throw new Error('Could not load demo session.');
  return response.json();
}

export async function getPages(sessionId: string): Promise<PageRecord[]> {
  const response = await fetch(`/api/sessions/${sessionId}/pages`);
  if (!response.ok) throw new Error('Could not load extracted pages.');
  return response.json();
}

export async function uploadDocuments(sessionId: string, files: FileList): Promise<UploadResponse> {
  const form = new FormData();
  Array.from(files).forEach((file) => form.append('files', file));
  const response = await fetch(`/api/sessions/${sessionId}/documents`, {
    method: 'POST',
    body: form
  });
  if (!response.ok) throw new Error('PDF upload or extraction failed.');
  return response.json();
}

export async function buildIndex(sessionId: string): Promise<IndexResponse> {
  const response = await fetch(`/api/sessions/${sessionId}/index`, { method: 'POST' });
  if (!response.ok) throw new Error('Could not build retrieval index.');
  return response.json();
}

export async function askQuestion(sessionId: string, question: string): Promise<AnswerResponse> {
  const response = await fetch(`/api/sessions/${sessionId}/questions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: 5 })
  });
  if (!response.ok) throw new Error('Could not answer the question.');
  return response.json();
}
