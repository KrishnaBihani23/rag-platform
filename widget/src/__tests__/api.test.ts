/**
 * The SSE reader and the visitor-facing error mapping.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { type ChatFinal, type Session, WidgetError, streamChat } from '../api';
import { strings } from '../strings';

const session: Session = { token: 'tok', apiBase: '', visitorId: 'v1' };

function sse(chunks: string[], status = 200): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, { status, headers: { 'Content-Type': 'text/event-stream' } });
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn());
});
afterEach(() => {
  vi.unstubAllGlobals();
});

describe('streamChat', () => {
  it('delivers stages before tokens and replaces the streamed text with the final', async () => {
    vi.mocked(fetch).mockResolvedValue(
      sse([
        'event: meta\ndata: {"conversation_id":"c1","message_id":"m1"}\n\n',
        'event: status\ndata: {"stage":"searching"}\n\n',
        'event: status\ndata: {"stage":"reading"}\n\n',
        'event: status\ndata: {"stage":"writing"}\n\n',
        'event: token\ndata: {"text":"The fee "}\n\n',
        'event: token\ndata: {"text":"is 52000 [1]."}\n\n',
        'event: final\ndata: {"answer":"The fee is 52000 [1].","citations":[],"answer_status":"answered","status_reason":null,"message_id":"m1"}\n\n',
        'event: done\ndata: {}\n\n',
      ]),
    );

    const order: string[] = [];
    let final: ChatFinal | null = null;
    await streamChat(
      session,
      { message: 'fee?' },
      {
        onStage: (stage) => order.push(`stage:${stage}`),
        onToken: () => order.push('token'),
        onFinal: (value) => {
          final = value;
          order.push('final');
        },
      },
    );

    expect(order).toEqual([
      'stage:searching',
      'stage:reading',
      'stage:writing',
      'token',
      'token',
      'final',
    ]);
    expect(final).not.toBeNull();
    expect((final as unknown as ChatFinal).answer).toBe('The fee is 52000 [1].');
  });

  it('reassembles a frame split across network chunks', async () => {
    vi.mocked(fetch).mockResolvedValue(
      sse(['event: tok', 'en\ndata: {"text":"hel', 'lo"}\n\nevent: done\ndata: {}\n\n']),
    );
    const tokens: string[] = [];
    await streamChat(session, { message: 'x' }, { onToken: (t) => tokens.push(t) });
    expect(tokens).toEqual(['hello']);
  });

  it('sends the bearer token and never a cookie', async () => {
    vi.mocked(fetch).mockResolvedValue(sse(['event: done\ndata: {}\n\n']));
    await streamChat(session, { message: 'x' }, {});

    const [, init] = vi.mocked(fetch).mock.calls[0];
    expect((init?.headers as Record<string, string>).Authorization).toBe('Bearer tok');
    // No `credentials: include`: the widget has no ambient credentials, which is
    // what keeps CSRF off this surface.
    expect(init?.credentials).toBeUndefined();
  });

  it.each([
    [
      429,
      { error: { code: 'rate_limited', message: 'Please wait a moment.' } },
      'Please wait a moment.',
    ],
    [
      503,
      { error: { code: 'quota_exceeded', message: 'billing detail the visitor must not see' } },
      strings.errorQuota,
    ],
    [401, { error: { code: 'token_invalid', message: 'x' } }, strings.errorExpired],
  ])('maps a %i to a sentence a visitor can act on', async (status, body, expected) => {
    vi.mocked(fetch).mockResolvedValue(new Response(JSON.stringify(body), { status }));
    let error: WidgetError | null = null;
    await streamChat(session, { message: 'x' }, { onError: (e) => (error = e) });

    expect(error).not.toBeNull();
    expect((error as unknown as WidgetError).friendly).toBe(expected);
    expect((error as unknown as WidgetError).friendly).not.toMatch(/\b(429|503|401)\b/);
  });

  it('reports a network failure as offline, not as a server error', async () => {
    vi.mocked(fetch).mockRejectedValue(new TypeError('Failed to fetch'));
    let error: WidgetError | null = null;
    await streamChat(session, { message: 'x' }, { onError: (e) => (error = e) });
    expect((error as unknown as WidgetError).friendly).toBe(strings.errorOffline);
  });

  it('survives a response that is not our error shape', async () => {
    vi.mocked(fetch).mockResolvedValue(
      new Response('<html>502 Bad Gateway</html>', { status: 502 }),
    );
    let error: WidgetError | null = null;
    await streamChat(session, { message: 'x' }, { onError: (e) => (error = e) });
    expect((error as unknown as WidgetError).friendly).toBe(strings.errorGeneric);
  });

  it('ignores an event type it does not know', async () => {
    vi.mocked(fetch).mockResolvedValue(
      sse([
        'event: telepathy\ndata: {"x":1}\n\n',
        'event: token\ndata: {"text":"ok"}\n\n',
        'event: done\ndata: {}\n\n',
      ]),
    );
    const tokens: string[] = [];
    await streamChat(session, { message: 'x' }, { onToken: (t) => tokens.push(t) });
    expect(tokens).toEqual(['ok']);
  });

  it('does not report an abort as an error', async () => {
    const abort = new DOMException('aborted', 'AbortError');
    vi.mocked(fetch).mockRejectedValue(abort);
    const onError = vi.fn();
    await streamChat(session, { message: 'x' }, { onError });
    expect(onError).not.toHaveBeenCalled();
  });
});
