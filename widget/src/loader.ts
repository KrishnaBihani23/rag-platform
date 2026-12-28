/**
 * The script a customer pastes into their website.
 *
 *   <script src="https://widget.example.com/w/loader.js"
 *           data-site-key="pk_..." async></script>
 *
 * WHAT THIS FILE IS NOT ALLOWED TO DO, and why each matters:
 *
 * - It touches the host page's DOM only to append ONE iframe. Everything the
 *   visitor sees is inside that iframe, which is why the widget cannot collide
 *   with the host site's CSS and the host site's CSS cannot break the widget.
 *   Institute websites are WordPress themes with `* { box-sizing: ... }` and
 *   `div { line-height: 3 }` in them; an inline widget would be unshippable.
 * - It reads no cookies and no storage belonging to the host page. The visitor
 *   id lives in the IFRAME's localStorage, which is our own origin.
 * - It defines one namespaced global and nothing else.
 * - It posts the session token to the widget origin EXACTLY, never '*', so the
 *   token cannot be read by a hostile frame that happens to be listening.
 *
 * Budget: under 8 KB gzipped, checked in CI. That is why this is plain
 * TypeScript with no framework - the whole point of the loader is to be the
 * cheapest possible thing on a page that has not opted into a chat widget yet.
 */

import { parseFrameMessage } from './protocol';

interface WidgetConfig {
  /** False when this page's origin is not allowed for this bot. */
  enabled: boolean;
  display_name: string;
  logo_url: string | null;
  primary_colour: string;
  position: 'bottom-right' | 'bottom-left';
  launcher_label: string;
  status: string;
}

interface SessionResponse {
  token: string;
  expires_at: string;
  visitor_id: string;
  bot_id: string;
}

const NAMESPACE = '__ragWidget';
const FRAME_ID = 'rag-widget-frame';

// Closed, the iframe is only as big as the bubble, so it covers none of the host
// page and intercepts no clicks meant for it.
const CLOSED = { width: 72, height: 72 };
const OPEN = { width: 400, height: 640 };
// Below this the panel goes full-screen: a 400px panel on a 360px phone is worse
// than useless.
const MOBILE_BREAKPOINT = 640;

// The script's own src is the only reliable way to learn where the widget is
// served from. Reading it from a data attribute would let a mistake in the
// snippet point the token somewhere else.
function widgetOrigin(script: HTMLScriptElement): string {
  try {
    return new URL(script.src).origin;
  } catch {
    return '';
  }
}

function currentScript(): HTMLScriptElement | null {
  const explicit = document.currentScript as HTMLScriptElement | null;
  if (explicit && explicit.src) return explicit;
  // `document.currentScript` is null inside a module or when the script was
  // injected by a tag manager, which is common on the sites this runs on.
  const all = document.querySelectorAll<HTMLScriptElement>('script[data-site-key]');
  return all.length ? all[all.length - 1] : null;
}

function style(frame: HTMLIFrameElement, open: boolean, position: string): void {
  const mobile = window.innerWidth < MOBILE_BREAKPOINT;
  const size = open ? OPEN : CLOSED;
  const fullScreen = open && mobile;

  const css: Record<string, string> = {
    position: 'fixed',
    border: '0',
    // High, but not 2147483647: a cookie banner that must sit above a chat
    // bubble is a legitimate thing, and leaving headroom is politer than winning
    // every z-index fight on someone else's site.
    zIndex: '2147483000',
    colorScheme: 'normal',
    background: 'transparent',
    transition: 'width .18s ease, height .18s ease',
  };

  if (fullScreen) {
    css.inset = '0';
    css.width = '100%';
    css.height = '100%';
    css.transition = 'none';
  } else {
    css.bottom = '16px';
    css.width = size.width + 'px';
    css.height = size.height + 'px';
    css.maxWidth = 'calc(100vw - 32px)';
    css.maxHeight = 'calc(100vh - 32px)';
    if (position === 'bottom-left') css.left = '16px';
    else css.right = '16px';
  }

  // Assigned property by property rather than via cssText, so a theme's
  // `iframe { ... }` rule cannot survive but nothing else is clobbered either.
  for (const key of Object.keys(css)) {
    (frame.style as unknown as Record<string, string>)[key] = css[key];
  }
}

async function boot(): Promise<void> {
  const script = currentScript();
  if (!script) return;

  const siteKey = script.getAttribute('data-site-key');
  if (!siteKey) return;

  const origin = widgetOrigin(script);
  if (!origin) return;

  // Guard against the snippet being pasted twice, which happens constantly when
  // someone adds it to both a theme footer and a plugin.
  const w = window as unknown as Record<string, unknown>;
  if (w[NAMESPACE]) return;
  w[NAMESPACE] = { version: 1 };

  // The API base may differ from the widget origin in production
  // (api.<domain> vs widget.<domain>); the config endpoint is on the API.
  const apiBase = script.getAttribute('data-api') || origin;

  let config: WidgetConfig;
  try {
    const response = await fetch(`${apiBase}/w/v1/config/${encodeURIComponent(siteKey)}`);
    if (!response.ok) return;
    config = (await response.json()) as WidgetConfig;
  } catch {
    // A chatbot that cannot reach its own API must leave no trace on the page.
    // Not even a console error: the host site's developers did not ask for our
    // problems in their console.
    return;
  }

  // Not allowed here, or not published: stop BEFORE any request that would fail.
  // A refused session is a 403 the browser prints to the host page's console
  // whatever this script does with it, and the site owner should hear about a
  // missing allowlist entry from their dashboard rather than from stray errors in
  // their own devtools. Nothing has been added to the page at this point.
  if (!config.enabled || config.status !== 'live') return;

  const frame = document.createElement('iframe');
  frame.id = FRAME_ID;
  frame.title = config.display_name ? `${config.display_name} chat` : 'Chat';
  frame.setAttribute('aria-label', frame.title);
  // allow-same-origin so the frame can use ITS OWN localStorage for the visitor
  // id; allow-scripts because it is an app. Both are scoped to the widget
  // origin, not the host page, so this grants nothing over the customer's site.
  frame.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-popups allow-forms');
  frame.setAttribute('loading', 'lazy');
  frame.src = `${origin}/w/frame/${encodeURIComponent(siteKey)}`;
  style(frame, false, config.position);

  let open = false;
  const onResize = (): void => style(frame, open, config.position);
  window.addEventListener('resize', onResize, { passive: true });

  window.addEventListener('message', (event: MessageEvent) => {
    // The origin, the sending window and the payload shape are all checked in
    // parseFrameMessage; dropping any one of them means any page or frame could
    // drive the widget.
    const data = parseFrameMessage(event, origin, frame.contentWindow);
    if (!data) return;

    if (data.type === 'resize') {
      open = !!data.open;
      style(frame, open, config.position);
    } else if (data.type === 'visitor') {
      // The iframe owns the visitor id; the loader only relays it so a session
      // can reuse it.
      startSession(siteKey, apiBase, origin, frame, data.visitorId);
    } else if (data.type === 'ready') {
      startSession(siteKey, apiBase, origin, frame, null);
    }
  });

  document.body.appendChild(frame);
}

let sessionStarted = false;

async function startSession(
  siteKey: string,
  apiBase: string,
  origin: string,
  frame: HTMLIFrameElement,
  visitorId: string | null,
): Promise<void> {
  if (sessionStarted) return;
  sessionStarted = true;

  let session: SessionResponse;
  try {
    const response = await fetch(`${apiBase}/w/v1/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ site_key: siteKey, visitor_id: visitorId || undefined }),
    });
    if (!response.ok) {
      // A refused origin or an unpublished bot. The frame is told so it can stay
      // silent, and nothing is written to the host page's console - a site owner
      // whose domain is not on the allowlist should hear that from their
      // dashboard, not from a stranger's devtools.
      frame.contentWindow?.postMessage(
        { source: 'rag-widget-host', type: 'session-failed', status: response.status },
        origin,
      );
      sessionStarted = false;
      return;
    }
    session = (await response.json()) as SessionResponse;
  } catch {
    sessionStarted = false;
    return;
  }

  // targetOrigin is the widget origin EXACTLY, never '*'. With '*' any frame
  // that has navigated itself could read the token.
  frame.contentWindow?.postMessage(
    {
      source: 'rag-widget-host',
      type: 'session',
      token: session.token,
      visitorId: session.visitor_id,
      expiresAt: session.expires_at,
      apiBase,
    },
    origin,
  );
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', () => void boot());
} else {
  void boot();
}
