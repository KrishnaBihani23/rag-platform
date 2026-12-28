/**
 * Reads the playground's Server-Sent Event stream.
 *
 * Written against fetch + ReadableStream rather than EventSource for one reason:
 * EventSource can only issue GET requests, and the question has to be POSTed —
 * putting a visitor's message in a query string would land it in every access log
 * and browser history along the way.
 *
 * The caller gets callbacks rather than a promise of the whole answer, because
 * the point of streaming is that the first token is shown before the last one
 * exists.
 */

import { ApiError, parseErrorBody } from '@/lib/api';
import type { AnswerStatus, Citation } from '@/lib/api';

export interface ChatMeta {
  conversation_id: string;
  message_id: string;
  user_message_id: string;
}

export interface ChatFinal {
  answer: string;
  citations: Citation[];
  answer_status: AnswerStatus;
  status_reason: string | null;
  message_id: string;
}

/**
 * Coarse progress, in the order the server emits them. There is deliberately no
 * percentage: the durations vary by an order of magnitude between a cached
 * embedding and a cold one, so any bar would be a lie.
 */
export type ChatStage = 'searching' | 'reading' | 'writing';

export interface ChatStreamHandlers {
  onMeta?: (meta: ChatMeta) => void;
  onStatus?: (stage: ChatStage) => void;
  onToken?: (text: string) => void;
  onFinal?: (final: ChatFinal) => void;
  onError?: (error: { code: string; message: string }) => void;
}

/**
 * Streams one answer. Returns when the server sends `done` or the signal aborts.
 *
 * Aborting matters: it closes the connection, which is what tells the server to
 * cancel the model call rather than pay for an answer nobody is reading.
 */
export async function streamChat(
  botId: string,
  body: { message: string; conversation_id?: string },
  handlers: ChatStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/v1/bots/${botId}/playground/chat`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok) {
    let parsed: unknown = null;
    try {
      parsed = await response.json();
    } catch {
      // A proxy error page rather than our own error shape.
    }
    throw parseErrorBody(response.status, parsed);
  }
  if (!response.body) {
    throw new ApiError(500, 'no_stream', 'The server sent no response body.', null);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // Frames are separated by a blank line; anything after the last one is a
      // partial frame and must stay in the buffer.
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

/** Handles one frame. Returns true when the stream is finished. */
function dispatch(frame: string, handlers: ChatStreamHandlers): boolean {
  let event = 'message';
  const dataLines: string[] = [];

  for (const line of frame.split('\n')) {
    if (line.startsWith('event: ')) {
      event = line.slice(7).trim();
    } else if (line.startsWith('data: ')) {
      dataLines.push(line.slice(6));
    }
  }
  if (dataLines.length === 0) return false;

  let data: unknown;
  try {
    data = JSON.parse(dataLines.join('\n'));
  } catch {
    return false;
  }

  switch (event) {
    case 'meta':
      handlers.onMeta?.(data as ChatMeta);
      return false;
    case 'status':
      handlers.onStatus?.((data as { stage: ChatStage }).stage);
      return false;
    case 'token':
      handlers.onToken?.((data as { text: string }).text);
      return false;
    case 'final':
      handlers.onFinal?.(data as ChatFinal);
      return false;
    case 'error':
      handlers.onError?.(data as { code: string; message: string });
      return false;
    case 'done':
      return true;
    default:
      return false;
  }
}
