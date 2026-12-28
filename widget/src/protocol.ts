/**
 * The postMessage protocol between the loader (on the customer's page) and the
 * widget (in the iframe), and the checks that decide whether a message is ours.
 *
 * A window will receive messages from ANYTHING that holds a reference to it - an
 * ad iframe, a browser extension, a script injected by another plugin on the same
 * WordPress site. So each direction checks the same three things, and every one
 * is load-bearing:
 *
 *   1. the sender is the window we expect (not merely "some window"),
 *   2. the payload has our exact shape and tag,
 *   3. (loader side only) the origin is the widget's - the iframe cannot know its
 *      parent's origin, which is why its check is on the sender window instead.
 *
 * Kept in one dependency-free file so both bundles use the identical logic and
 * the tests exercise the code that actually ships.
 */

/** Messages the iframe sends UP to the loader. */
export type FrameMessage =
  | { source: 'rag-widget'; type: 'ready' }
  | { source: 'rag-widget'; type: 'resize'; open: boolean }
  | { source: 'rag-widget'; type: 'visitor'; visitorId: string };

/** Messages the loader sends DOWN to the iframe. */
export type HostMessage =
  | {
      source: 'rag-widget-host';
      type: 'session';
      token: string;
      visitorId: string;
      expiresAt: string;
      apiBase: string;
    }
  | { source: 'rag-widget-host'; type: 'session-failed'; status: number };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * A message from the iframe, as the loader sees it. Null means "not ours, ignore".
 *
 * `origin` is the widget's exact origin and `frameWindow` the iframe we created.
 * Both must match: checking only the origin would accept a message from any other
 * widget frame on the page, and checking only the window would accept a frame
 * that had navigated itself elsewhere.
 */
export function parseFrameMessage(
  event: { origin: string; source: unknown; data: unknown },
  origin: string,
  frameWindow: unknown,
): FrameMessage | null {
  if (event.origin !== origin) return null;
  if (!frameWindow || event.source !== frameWindow) return null;
  const data = event.data;
  if (!isRecord(data) || data.source !== 'rag-widget') return null;

  switch (data.type) {
    case 'ready':
      return { source: 'rag-widget', type: 'ready' };
    case 'resize':
      return { source: 'rag-widget', type: 'resize', open: data.open === true };
    case 'visitor':
      // Bounded: the id is relayed into a request body, and an unbounded string
      // from a message is a way to make us send an enormous one.
      return typeof data.visitorId === 'string' && data.visitorId.length <= 64
        ? { source: 'rag-widget', type: 'visitor', visitorId: data.visitorId }
        : null;
    default:
      return null;
  }
}

/**
 * A message from the loader, as the iframe sees it. Null means "ignore".
 *
 * The iframe cannot know its parent's origin, so the sender check is the window:
 * only `window.parent`. That is also what the brief asks for, and it is
 * sufficient because the token is only ever SENT to a window the loader named
 * with an exact targetOrigin.
 */
export function parseHostMessage(
  event: { source: unknown; data: unknown },
  parent: unknown,
): HostMessage | null {
  if (!parent || event.source !== parent) return null;
  const data = event.data;
  if (!isRecord(data) || data.source !== 'rag-widget-host') return null;

  if (data.type === 'session') {
    if (typeof data.token !== 'string' || !data.token) return null;
    return {
      source: 'rag-widget-host',
      type: 'session',
      token: data.token,
      visitorId: typeof data.visitorId === 'string' ? data.visitorId : '',
      expiresAt: typeof data.expiresAt === 'string' ? data.expiresAt : '',
      apiBase: typeof data.apiBase === 'string' ? data.apiBase : '',
    };
  }
  if (data.type === 'session-failed') {
    return {
      source: 'rag-widget-host',
      type: 'session-failed',
      status: typeof data.status === 'number' ? data.status : 0,
    };
  }
  return null;
}
