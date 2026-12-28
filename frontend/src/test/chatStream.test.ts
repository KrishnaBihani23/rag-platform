import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError } from '@/lib/api';
import type { ChatFinal, ChatMeta } from '@/lib/chatStream';
import { streamChat } from '@/lib/chatStream';

/** Builds a Response whose body streams `chunks` in order. */
function sseResponse(chunks: string[], status = 200): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, {
    status,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

const FRAMES = [
  'event: meta\ndata: {"conversation_id":"c1","message_id":"m1","user_message_id":"u1"}\n\n',
  'event: token\ndata: {"text":"The fee "}\n\n',
  'event: token\ndata: {"text":"is 45000 [1]."}\n\n',
  'event: final\ndata: {"answer":"The fee is 45000 [1].","citations":[{"n":1,"document_id":"d1",' +
    '"title":"Prospectus","url":null,"filename":"prospectus.docx","page_start":2,' +
    '"heading_path":"Courses","snippet":"Fee is 45000"}],"answer_status":"answered",' +
    '"status_reason":null,"message_id":"m1"}\n\n',
  'event: done\ndata: {}\n\n',
];

describe('streamChat', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn());
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('dispatches meta, tokens and final in order', async () => {
    vi.mocked(fetch).mockResolvedValue(sseResponse(FRAMES));

    const tokens: string[] = [];
    let meta: ChatMeta | null = null;
    let final: ChatFinal | null = null;

    await streamChat(
      'bot-1',
      { message: 'What is the fee?' },
      {
        onMeta: (value) => {
          meta = value;
        },
        onToken: (text) => tokens.push(text),
        onFinal: (value) => {
          final = value;
        },
      },
    );

    expect(meta).not.toBeNull();
    expect(meta!.conversation_id).toBe('c1');
    expect(tokens).toEqual(['The fee ', 'is 45000 [1].']);
    expect(final).not.toBeNull();
    expect(final!.answer_status).toBe('answered');
    expect(final!.citations).toHaveLength(1);
    expect(final!.citations[0]!.page_start).toBe(2);
  });

  it('POSTs the message rather than putting it in a query string', async () => {
    vi.mocked(fetch).mockResolvedValue(sseResponse(FRAMES));

    await streamChat('bot-1', { message: 'secret question' }, {});

    const [url, init] = vi.mocked(fetch).mock.calls[0]!;
    expect(url).toBe('/api/v1/bots/bot-1/playground/chat');
    expect((init as RequestInit).method).toBe('POST');
    expect((init as RequestInit).credentials).toBe('include');
    // The question must not be in the URL: it would land in every access log and
    // the browser's history.
    expect(String(url)).not.toContain('secret');
    expect(JSON.parse(String((init as RequestInit).body))).toEqual({
      message: 'secret question',
    });
  });

  it('reassembles a frame split across network chunks', async () => {
    // A real stream does not split on frame boundaries.
    const split = [
      'event: meta\ndata: {"conversation_id":"c1","message_id":"m1","user_m',
      'essage_id":"u1"}\n\nevent: token\ndata: {"text":"Hel',
      'lo"}\n\nevent: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(split));

    const tokens: string[] = [];
    let meta: ChatMeta | null = null;
    await streamChat(
      'bot-1',
      { message: 'hi' },
      {
        onMeta: (value) => {
          meta = value;
        },
        onToken: (text) => tokens.push(text),
      },
    );

    expect(meta).not.toBeNull();
    expect(meta!.message_id).toBe('m1');
    expect(tokens).toEqual(['Hello']);
  });

  it('stops reading after done', async () => {
    const extra = [...FRAMES, 'event: token\ndata: {"text":"should not arrive"}\n\n'];
    vi.mocked(fetch).mockResolvedValue(sseResponse(extra));

    const tokens: string[] = [];
    await streamChat('bot-1', { message: 'q' }, { onToken: (text) => tokens.push(text) });

    expect(tokens).not.toContain('should not arrive');
  });

  it('surfaces an error event without throwing', async () => {
    const frames = [
      'event: meta\ndata: {"conversation_id":"c1","message_id":"m1","user_message_id":"u1"}\n\n',
      'event: error\ndata: {"code":"llm_timeout","message":"Please try again."}\n\n',
      'event: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(frames));

    const errors: { code: string; message: string }[] = [];
    await streamChat('bot-1', { message: 'q' }, { onError: (value) => errors.push(value) });

    expect(errors).toEqual([{ code: 'llm_timeout', message: 'Please try again.' }]);
  });

  it('throws a typed ApiError when the request itself is rejected', async () => {
    vi.mocked(fetch).mockResolvedValue(
      new Response(
        JSON.stringify({
          error: { code: 'message_too_long', message: 'Too long.', request_id: 'r1' },
        }),
        { status: 400, headers: { 'Content-Type': 'application/json' } },
      ),
    );

    await expect(streamChat('bot-1', { message: 'x'.repeat(2000) }, {})).rejects.toThrowError(
      ApiError,
    );
  });

  it('ignores a frame with malformed JSON rather than aborting the stream', async () => {
    const frames = [
      'event: token\ndata: {not json}\n\n',
      'event: token\ndata: {"text":"ok"}\n\n',
      'event: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(frames));

    const tokens: string[] = [];
    await streamChat('bot-1', { message: 'q' }, { onToken: (text) => tokens.push(text) });

    expect(tokens).toEqual(['ok']);
  });
});

describe('streamChat status events', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn());
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('reports each stage before the first token', async () => {
    // The whole reason the stages exist: embedding, retrieval and reranking run
    // for over a second before the model says anything, and an idle box reads as
    // broken.
    const frames = [
      'event: meta\ndata: {"conversation_id":"c1","message_id":"m1","user_message_id":"u1"}\n\n',
      'event: status\ndata: {"stage":"searching"}\n\n',
      'event: status\ndata: {"stage":"reading"}\n\n',
      'event: status\ndata: {"stage":"writing"}\n\n',
      'event: token\ndata: {"text":"The fee is 45000 [1]."}\n\n',
      'event: final\ndata: {"answer":"The fee is 45000 [1].","citations":[],' +
        '"answer_status":"answered","status_reason":null,"message_id":"m1"}\n\n',
      'event: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(frames));

    const order: string[] = [];

    await streamChat(
      'bot-1',
      { message: 'What is the fee?' },
      {
        onStatus: (stage) => order.push(`status:${stage}`),
        onToken: () => order.push('token'),
        onFinal: () => order.push('final'),
      },
    );

    expect(order).toEqual([
      'status:searching',
      'status:reading',
      'status:writing',
      'token',
      'final',
    ]);
  });

  it('ignores a stage it does not know', async () => {
    // Forward compatibility: a new stage added server-side must not break an old
    // tab that is still open.
    const frames = [
      'event: status\ndata: {"stage":"polishing"}\n\n',
      'event: token\ndata: {"text":"hello"}\n\n',
      'event: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(frames));

    const stages: string[] = [];
    const tokens: string[] = [];
    await streamChat(
      'bot-1',
      { message: 'hi' },
      { onStatus: (stage) => stages.push(stage), onToken: (text) => tokens.push(text) },
    );

    expect(stages).toEqual(['polishing']);
    expect(tokens).toEqual(['hello']);
  });

  it('survives a stream with no status events at all', async () => {
    // Smalltalk short-circuits before any stage is emitted.
    const frames = [
      'event: meta\ndata: {"conversation_id":"c1","message_id":"m1","user_message_id":"u1"}\n\n',
      'event: token\ndata: {"text":"Hello!"}\n\n',
      'event: final\ndata: {"answer":"Hello!","citations":[],"answer_status":"smalltalk",' +
        '"status_reason":"greeting","message_id":"m1"}\n\n',
      'event: done\ndata: {}\n\n',
    ];
    vi.mocked(fetch).mockResolvedValue(sseResponse(frames));

    const stages: string[] = [];
    let final: ChatFinal | null = null;
    await streamChat(
      'bot-1',
      { message: 'hi' },
      {
        onStatus: (stage) => stages.push(stage),
        onFinal: (value) => {
          final = value;
        },
      },
    );

    expect(stages).toEqual([]);
    expect(final).not.toBeNull();
    expect(final!.answer_status).toBe('smalltalk');
  });
});
