import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ApiError, LOGIN_PATH, apiRequest, parseErrorBody } from '@/lib/api';

describe('parseErrorBody', () => {
  it('maps the backend error shape onto ApiError', () => {
    const error = parseErrorBody(404, {
      error: { code: 'not_found', message: 'Bot not found.', request_id: 'req-1' },
    });

    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(404);
    expect(error.code).toBe('not_found');
    expect(error.message).toBe('Bot not found.');
    expect(error.requestId).toBe('req-1');
  });

  it('falls back to a generic error for an unrecognised body', () => {
    const error = parseErrorBody(502, '<html>bad gateway</html>');

    expect(error.status).toBe(502);
    expect(error.code).toBe('unknown_error');
    expect(error.requestId).toBeNull();
  });

  it('keeps the extra fields the backend attaches, without mixing them into message', () => {
    // A duplicate upload carries the existing document's id so the dashboard can
    // point the user at the file they already have.
    const error = parseErrorBody(409, {
      error: {
        code: 'duplicate_document',
        message: 'This file has already been uploaded to this knowledge base.',
        request_id: 'req-9',
        document_id: 'doc-123',
      },
    });

    expect(error.code).toBe('duplicate_document');
    expect(error.details).toEqual({ document_id: 'doc-123' });
    expect(error.details.code).toBeUndefined();
    expect(error.details.request_id).toBeUndefined();
  });
});

describe('apiRequest', () => {
  const assign = vi.fn();

  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn());
    // window.location is not configurable in jsdom; replace just the method used.
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: { assign, href: 'http://localhost:5173/' },
    });
    assign.mockClear();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  function mockResponse(status: number, body: unknown) {
    return {
      ok: status >= 200 && status < 300,
      status,
      json: async () => body,
    } as Response;
  }

  it('sends cookies and returns the parsed payload', async () => {
    vi.mocked(fetch).mockResolvedValue(mockResponse(200, { status: 'ok' }));

    const result = await apiRequest<{ status: string }>('/tenant');

    expect(result).toEqual({ status: 'ok' });
    const [url, init] = vi.mocked(fetch).mock.calls[0]!;
    expect(url).toBe('/api/v1/tenant');
    expect((init as RequestInit).credentials).toBe('include');
  });

  it('throws a typed ApiError and redirects to login on a 401', async () => {
    vi.mocked(fetch).mockResolvedValue(
      mockResponse(401, {
        error: { code: 'unauthorized', message: 'Authentication required.', request_id: 'req-2' },
      }),
    );

    await expect(apiRequest('/bots')).rejects.toThrowError(ApiError);
    expect(assign).toHaveBeenCalledWith(LOGIN_PATH);
  });

  it('does not redirect when /auth/me answers 401', async () => {
    vi.mocked(fetch).mockResolvedValue(
      mockResponse(401, {
        error: { code: 'unauthorized', message: 'Authentication required.', request_id: 'req-3' },
      }),
    );

    await expect(apiRequest('/auth/me')).rejects.toThrowError(ApiError);
    expect(assign).not.toHaveBeenCalled();
  });
});
