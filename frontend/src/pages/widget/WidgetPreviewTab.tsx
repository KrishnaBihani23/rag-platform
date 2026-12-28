/**
 * Chatbot -> Preview: the REAL widget, inside the dashboard.
 *
 * Not a mock-up. This renders the same frame page, bundle and API a visitor gets,
 * which is what makes it worth looking at: what you see is what they will see,
 * including the real answers from your real documents.
 *
 * It works for a DRAFT bot, which the public session endpoint refuses. The
 * difference is a preview token issued to a logged-in member, marked so its
 * conversations are stored as playground chats and do not appear in widget
 * analytics. This component plays the loader's part: it hands that token to the
 * iframe with an exact targetOrigin, and listens only to that frame.
 */

import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';

import { Alert } from '@/components/ui/alert';
import { Card, CardContent } from '@/components/ui/card';
import { api } from '@/lib/api';
import type { PreviewToken } from '@/lib/api';

interface FrameMessage {
  source: 'rag-widget';
  type: 'ready' | 'visitor' | 'resize';
}

function isFrameMessage(data: unknown): data is FrameMessage {
  return (
    typeof data === 'object' &&
    data !== null &&
    (data as { source?: unknown }).source === 'rag-widget' &&
    typeof (data as { type?: unknown }).type === 'string'
  );
}

export function WidgetPreviewTab({ botId }: { botId: string }) {
  const frame = useRef<HTMLIFrameElement | null>(null);
  const [delivered, setDelivered] = useState(false);

  // A fresh token per visit: it is cheap, short-lived, and the preview should
  // never be the thing that fails because a token expired in a background tab.
  const preview = useQuery<PreviewToken>({
    queryKey: ['widget-preview-token', botId],
    queryFn: () => api.widgetPreviewToken(botId),
    staleTime: 0,
    gcTime: 0,
  });

  useEffect(() => {
    if (!preview.data) return;
    // A typed constant, not `preview.data`: onMessage below is a hoisted function
    // declaration and would not keep the narrowing from the guard above.
    const data: PreviewToken = preview.data;

    function onMessage(event: MessageEvent): void {
      // The sender must be OUR iframe and the origin the widget's, exactly - the
      // same two checks the real loader makes. Anything else on the dashboard
      // page (an extension, another frame) must not be able to trigger a token
      // being sent.
      if (event.origin !== data.widget_origin) return;
      if (event.source !== frame.current?.contentWindow) return;
      if (!isFrameMessage(event.data)) return;

      if (event.data.type === 'ready' || event.data.type === 'visitor') {
        // targetOrigin is the widget origin EXACTLY, never '*': with a wildcard,
        // a frame that had navigated itself elsewhere would receive the token.
        frame.current?.contentWindow?.postMessage(
          {
            source: 'rag-widget-host',
            type: 'session',
            token: data.token,
            visitorId: data.visitor_id,
            expiresAt: data.expires_at,
            apiBase: data.api_base,
          },
          data.widget_origin,
        );
        setDelivered(true);
      }
    }

    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [preview.data]);

  if (preview.isPending) return <p className="text-sm text-muted-foreground">Loading preview...</p>;
  if (preview.isError || !preview.data) {
    return <Alert variant="warning">Could not start the preview. Please try again.</Alert>;
  }

  const { widget_origin: origin, site_key: siteKey } = preview.data;

  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        This is your real chatbot, exactly as a visitor will see it - including answers from your
        own documents. It works even while your chatbot is a draft, and nothing you ask here counts
        towards your visitor numbers.
      </p>

      <Card>
        <CardContent className="p-4">
          {/* A stand-in browser window, so the chat has somewhere to sit. */}
          <div className="relative mx-auto h-[680px] w-full max-w-[760px] overflow-hidden rounded-lg border border-border bg-gradient-to-br from-slate-50 to-slate-100">
            <div className="flex h-9 items-center gap-1.5 border-b border-border bg-background px-3">
              <span className="h-2.5 w-2.5 rounded-full bg-red-300" />
              <span className="h-2.5 w-2.5 rounded-full bg-amber-300" />
              <span className="h-2.5 w-2.5 rounded-full bg-green-300" />
              <span className="ml-3 text-xs text-muted-foreground">your-website.example</span>
            </div>
            <p className="p-6 text-sm text-muted-foreground">Your website appears here.</p>

            <iframe
              ref={frame}
              title="Chatbot preview"
              src={`${origin}/w/frame/${encodeURIComponent(siteKey)}?open=1`}
              sandbox="allow-scripts allow-same-origin allow-popups allow-forms"
              className="absolute bottom-2 right-2 border-0"
              style={{ width: 400, height: 640, maxWidth: 'calc(100% - 16px)' }}
            />
          </div>
          {!delivered && (
            <p className="mt-2 text-center text-xs text-muted-foreground">Starting the chat...</p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
