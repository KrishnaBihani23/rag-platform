/**
 * The widget's talk to /w/v1.
 *
 * Everything here carries the bearer token the loader handed down. There are no
 * cookies anywhere in the widget: it runs on the customer's domain, where a
 * cookie would be third-party and blocked by default, and the absence of ambient
 * credentials is also what keeps CSRF off this surface entirely.
 */

import { strings } from './strings';

export interface Citation {
  n: number;
  document_id: string | null;
  title: string | null;
  url: string | null;
  filename: string | null;
  page_start: number | null;
  heading_path: string | null;
  snippet: string;
  /**
   * The cited chunk, up to 1,000 characters, behind "Show more".
   *
   * Sent with the answer rather than fetched on demand: the visitor is on
   * someone else's website, and a second round trip from there is a second
   * chance to fail.
   */
  expanded?: string;
}

export type AnswerStatus = 'answered' | 'no_info' | 'smalltalk' | 'error' | 'blocked';
export type Stage = 'searching' | 'reading' | 'writing';

export interface ChatFinal {
  answer: string;
  citations: Citation[];
  answer_status: AnswerStatus;
  status_reason: string | null;
  message_id: string;
}

export interface WidgetConfig {
  /** False when the requesting origin is not allowed for this bot. */
  enabled?: boolean;
  display_name: string;
  logo_url: string | null;
  primary_colour: string;
  position: 'bottom-right' | 'bottom-left';
  welcome_message: string;
  launcher_label: string;
  suggested_questions: string[];
  lead_form: { enabled: boolean; fields: string[]; consent_text: string };
  contact_phone: string | null;
  status: string;
}

export interface StoredMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  answer_status: AnswerStatus | null;
  feedback: 'up' | 'down' | null;
  created_at: string;
}

/** A failure the widget knows how to explain to a visitor. */
export class WidgetError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.code = code;
    this.status = status;
  }

  /** The sentence shown in the panel. Never a status code. */
  get friendly(): string {
    if (this.code === 'quota_exceeded') return strings.errorQuota;
    if (this.code === 'rate_limited') return this.message || strings.errorRateLimited;
    if (this.code === 'token_invalid') return strings.errorExpired;
    if (this.code === 'offline') return strings.errorOffline;
    return this.message || strings.errorGeneric;
  }
}

export interface Session {
  token: string;
  apiBase: string;
  visitorId: string;
}

async function parseError(response: Response): Promise<WidgetError> {
  let code = 'http_error';
  let message = '';
  try {
    const body = (await response.json()) as { error?: { code?: string; message?: string } };
    code = body.error?.code || code;
    message = body.error?.message || '';
  } catch {
    // A proxy error page rather than our own shape.
  }
  return new WidgetError(response.status, code, message);
}

async function request<T>(session: Session, path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${session.apiBase}${path}`, {
      ...init,
      headers: {
        ...(init.body ? { 'Content-Type': 'application/json' } : {}),
        Authorization: `Bearer ${session.token}`,
        ...(init.headers || {}),
      },
    });
  } catch {
    throw new WidgetError(0, 'offline', strings.errorOffline);
  }
  if (!response.ok) throw await parseError(response);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function loadHistory(
  session: Session,
  conversationId: string | null,
): Promise<{ conversation_id: string | null; messages: StoredMessage[] }> {
  const query = conversationId ? `?conversation_id=${encodeURIComponent(conversationId)}` : '';
  return request(session, `/w/v1/conversations/current${query}`);
}

export function sendFeedback(
  session: Session,
  messageId: string,
  rating: 'up' | 'down',
  comment?: string,
): Promise<void> {
  return request(session, '/w/v1/feedback', {
    method: 'POST',
    body: JSON.stringify({ message_id: messageId, rating, comment: comment || undefined }),
  });
}

export function submitLead(
  session: Session,
  lead: {
    name: string;
    phone: string;
    email?: string;
    course_interest?: string;
    conversation_id?: string | null;
    page_url?: string;
  },
): Promise<void> {
  return request(session, '/w/v1/leads', {
    method: 'POST',
    body: JSON.stringify({ ...lead, consent: true }),
  });
}

export async function refreshSession(session: Session): Promise<string> {
  const body = await request<{ token: string }>(session, '/w/v1/session/refresh', {
    method: 'POST',
  });
  return body.token;
}

export interface StreamHandlers {
  onMeta?: (meta: { conversation_id: string; message_id: string }) => void;
  onStage?: (stage: Stage) => void;
  onToken?: (text: string) => void;
  onFinal?: (final: ChatFinal) => void;
  onError?: (error: WidgetError) => void;
}

/**
 * Streams one answer.
 *
 * fetch + ReadableStream rather than EventSource, for the same reason the
 * dashboard does it: EventSource can only GET, and a visitor's question must be
 * POSTed rather than put in a URL that lands in every access log on the way.
 */
export async function streamChat(
  session: Session,
  body: { message: string; conversation_id?: string | null },
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${session.apiBase}/w/v1/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${session.token}`,
      },
      body: JSON.stringify({
        message: body.message,
        conversation_id: body.conversation_id || undefined,
      }),
      signal,
    });
  } catch (caught) {
    if ((caught as Error)?.name === 'AbortError') return;
    handlers.onError?.(new WidgetError(0, 'offline', strings.errorOffline));
    return;
  }

  if (!response.ok) {
    handlers.onError?.(await parseError(response));
    return;
  }
  if (!response.body) {
    handlers.onError?.(new WidgetError(500, 'no_stream', strings.errorGeneric));
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // Frames are separated by a blank line; whatever follows the last one is a
      // partial frame and stays in the buffer.
      let separator = buffer.indexOf('\n\n');
      while (separator !== -1) {
        const frame = buffer.slice(0, separator);
        buffer = buffer.slice(separator + 2);
        if (dispatch(frame, handlers)) return;
        separator = buffer.indexOf('\n\n');
      }
    }
  } finally {
    reader.releaseLock();
  }
}

/** Handles one SSE frame. Returns true when the stream is finished. */
function dispatch(frame: string, handlers: StreamHandlers): boolean {
  let event = 'message';
  const dataLines: string[] = [];

  for (const line of frame.split('\n')) {
    if (line.startsWith('event: ')) event = line.slice(7).trim();
    else if (line.startsWith('data: ')) dataLines.push(line.slice(6));
  }
  if (!dataLines.length) return false;

  let data: unknown;
  try {
    data = JSON.parse(dataLines.join('\n'));
  } catch {
    return false;
  }

  switch (event) {
    case 'meta':
      handlers.onMeta?.(data as { conversation_id: string; message_id: string });
      return false;
    case 'status':
      handlers.onStage?.((data as { stage: Stage }).stage);
      return false;
    case 'token':
      handlers.onToken?.((data as { text: string }).text);
      return false;
    case 'final':
      handlers.onFinal?.(data as ChatFinal);
      return false;
    case 'error': {
      const payload = data as { code: string; message: string };
      handlers.onError?.(new WidgetError(200, payload.code, payload.message));
      return false;
    }
    case 'done':
      return true;
    default:
      // An event this build does not know about must not break an open tab.
      return false;
  }
}
