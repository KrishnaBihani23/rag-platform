/**
 * Test group 8 (part): the message shape check ignores foreign messages.
 *
 * A window receives messages from anything holding a reference to it - an ad
 * frame, a browser extension, another plugin's script on the same WordPress
 * site. These tests are the difference between a widget that obeys the page and
 * one that obeys whoever shouts loudest.
 */
import { describe, expect, it } from 'vitest';

import { parseFrameMessage, parseHostMessage } from '../protocol';

const WIDGET = 'https://widget.example.com';
const FRAME = { name: 'our-frame' };
const OTHER_FRAME = { name: 'someone-elses-frame' };

describe('parseFrameMessage (loader side)', () => {
  const good = { origin: WIDGET, source: FRAME, data: { source: 'rag-widget', type: 'ready' } };

  it('accepts a well-formed message from our frame', () => {
    expect(parseFrameMessage(good, WIDGET, FRAME)).toEqual({ source: 'rag-widget', type: 'ready' });
  });

  it('ignores a message from the wrong origin', () => {
    expect(
      parseFrameMessage({ ...good, origin: 'https://evil.example' }, WIDGET, FRAME),
    ).toBeNull();
  });

  it('ignores a message from a different frame, even on the right origin', () => {
    // Another widget frame on the page, or ours after it navigated itself away.
    expect(parseFrameMessage({ ...good, source: OTHER_FRAME }, WIDGET, FRAME)).toBeNull();
  });

  it('ignores a message when our frame has no window yet', () => {
    expect(parseFrameMessage(good, WIDGET, null)).toBeNull();
  });

  it.each([
    ['no source tag', { type: 'ready' }],
    ['the wrong source tag', { source: 'something-else', type: 'ready' }],
    ['the host tag, reflected back', { source: 'rag-widget-host', type: 'ready' }],
    ['an unknown type', { source: 'rag-widget', type: 'self-destruct' }],
    ['a string', 'rag-widget'],
    ['an array', ['rag-widget', 'ready']],
    ['null', null],
    ['a number', 42],
    ['undefined', undefined],
  ])('ignores %s', (_label, data) => {
    expect(parseFrameMessage({ origin: WIDGET, source: FRAME, data }, WIDGET, FRAME)).toBeNull();
  });

  it('reads a resize request, treating anything but true as closed', () => {
    const open = parseFrameMessage(
      { ...good, data: { source: 'rag-widget', type: 'resize', open: true } },
      WIDGET,
      FRAME,
    );
    expect(open).toEqual({ source: 'rag-widget', type: 'resize', open: true });

    const sloppy = parseFrameMessage(
      { ...good, data: { source: 'rag-widget', type: 'resize', open: 'yes' } },
      WIDGET,
      FRAME,
    );
    expect(sloppy).toEqual({ source: 'rag-widget', type: 'resize', open: false });
  });

  it('accepts a visitor id but bounds its length and type', () => {
    const ok = parseFrameMessage(
      { ...good, data: { source: 'rag-widget', type: 'visitor', visitorId: 'a'.repeat(32) } },
      WIDGET,
      FRAME,
    );
    expect(ok).not.toBeNull();

    for (const visitorId of ['a'.repeat(65), 123, null, { x: 1 }]) {
      expect(
        parseFrameMessage(
          { ...good, data: { source: 'rag-widget', type: 'visitor', visitorId } },
          WIDGET,
          FRAME,
        ),
      ).toBeNull();
    }
  });
});

describe('parseHostMessage (iframe side)', () => {
  const PARENT = { name: 'parent' };
  const session = {
    source: 'rag-widget-host',
    type: 'session',
    token: 'tok',
    visitorId: 'v1',
    expiresAt: '2030-01-01T00:00:00Z',
    apiBase: 'https://api.example.com',
  };

  it('accepts a session from the parent window', () => {
    const parsed = parseHostMessage({ source: PARENT, data: session }, PARENT);
    expect(parsed).toMatchObject({ type: 'session', token: 'tok', visitorId: 'v1' });
  });

  it('ignores a session from any window that is not the parent', () => {
    // The whole point: another frame on the page must not be able to hand the
    // widget a token of its choosing.
    expect(parseHostMessage({ source: OTHER_FRAME, data: session }, PARENT)).toBeNull();
    expect(parseHostMessage({ source: null, data: session }, PARENT)).toBeNull();
  });

  it('ignores everything when there is no parent', () => {
    expect(parseHostMessage({ source: PARENT, data: session }, null)).toBeNull();
  });

  it.each([
    ['no token', { ...session, token: undefined }],
    ['an empty token', { ...session, token: '' }],
    ['a non-string token', { ...session, token: 12345 }],
    ['the wrong source tag', { ...session, source: 'rag-widget' }],
    ['an unknown type', { source: 'rag-widget-host', type: 'run-this', code: 'alert(1)' }],
    ['a string', 'session'],
    ['null', null],
  ])('ignores %s', (_label, data) => {
    expect(parseHostMessage({ source: PARENT, data }, PARENT)).toBeNull();
  });

  it('coerces missing optional fields rather than passing undefined through', () => {
    const parsed = parseHostMessage(
      { source: PARENT, data: { source: 'rag-widget-host', type: 'session', token: 'tok' } },
      PARENT,
    );
    expect(parsed).toMatchObject({ visitorId: '', expiresAt: '', apiBase: '' });
  });

  it('understands a refused session', () => {
    expect(
      parseHostMessage(
        {
          source: PARENT,
          data: { source: 'rag-widget-host', type: 'session-failed', status: 403 },
        },
        PARENT,
      ),
    ).toEqual({ source: 'rag-widget-host', type: 'session-failed', status: 403 });
  });
});
