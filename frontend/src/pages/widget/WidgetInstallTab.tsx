/**
 * Chatbot -> Install: the snippet, how to paste it, and whether it worked.
 *
 * The audience is an institute's admissions manager, not a developer, so the
 * steps name the actual menus of the tools they use (WordPress, Wix) rather than
 * saying "add it to your page's HTML".
 */

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Check, CheckCircle2, Circle, Copy, RefreshCw } from 'lucide-react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { api } from '@/lib/api';
import { timeAgo } from '@/lib/time';

export function WidgetInstallTab({ botId }: { botId: string }) {
  const [copied, setCopied] = useState(false);

  const settings = useQuery({
    queryKey: ['widget-settings', botId],
    queryFn: () => api.widgetSettings(botId),
  });
  const install = useQuery({
    queryKey: ['widget-install', botId],
    queryFn: () => api.widgetInstall(botId),
  });

  async function copy(): Promise<void> {
    if (!settings.data) return;
    try {
      await navigator.clipboard.writeText(settings.data.snippet);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard access can be refused (an insecure origin, a permissions
      // policy). The snippet is on screen and selectable, so say that rather
      // than failing silently.
      setCopied(false);
    }
  }

  if (settings.isPending) return <p className="text-sm text-muted-foreground">Loading...</p>;
  if (settings.isError || !settings.data) {
    return <Alert variant="warning">Could not load the installation details.</Alert>;
  }

  const { snippet, status } = settings.data;

  return (
    <div className="space-y-6">
      {status !== 'live' && (
        <Alert variant="warning">
          Your chatbot is still a draft, so it will not appear on your website yet. Set it to
          <strong> Live </strong>
          in the Settings tab when you are ready.
        </Alert>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Your snippet</CardTitle>
          <CardDescription>
            Paste this once, just before the closing &lt;/body&gt; tag of your website. It is the
            same on every page.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <pre
            className="overflow-x-auto rounded-md border border-border bg-secondary/50 p-3 text-xs"
            aria-label="Installation snippet"
          >
            <code>{snippet}</code>
          </pre>
          <Button type="button" variant="outline" size="sm" onClick={() => void copy()}>
            {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
            <span className="ml-1">{copied ? 'Copied' : 'Copy snippet'}</span>
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>How to add it</CardTitle>
        </CardHeader>
        <CardContent className="space-y-5 text-sm">
          <section>
            <h3 className="font-medium">A website you or a developer edit directly (HTML)</h3>
            <ol className="mt-1 list-decimal space-y-1 pl-5 text-muted-foreground">
              <li>Open the page file, or the shared footer file if your site has one.</li>
              <li>
                Paste the snippet on its own line immediately above{' '}
                <code className="font-mono">&lt;/body&gt;</code>.
              </li>
              <li>Save and upload the file. Reload your website.</li>
            </ol>
          </section>

          <section>
            <h3 className="font-medium">WordPress</h3>
            <ol className="mt-1 list-decimal space-y-1 pl-5 text-muted-foreground">
              <li>
                In the WordPress dashboard go to <strong>Plugins → Add New</strong> and install{' '}
                <strong>Insert Headers and Footers</strong> (or WPCode).
              </li>
              <li>
                Open its settings and paste the snippet into the <strong>Footer</strong> box.
              </li>
              <li>Click Save, then reload your website.</li>
            </ol>
          </section>

          <section>
            <h3 className="font-medium">Wix, Squarespace, Shopify and other website builders</h3>
            <ol className="mt-1 list-decimal space-y-1 pl-5 text-muted-foreground">
              <li>
                Find <strong>Custom code</strong> (Wix: <em>Settings → Custom Code</em>;
                Squarespace: <em>Settings → Advanced → Code Injection</em>).
              </li>
              <li>
                Add a new code snippet, paste ours, and choose <strong>Body – end</strong> and{' '}
                <strong>All pages</strong>.
              </li>
              <li>Publish your site, then reload it.</li>
            </ol>
          </section>
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="flex-row items-start justify-between space-y-0">
          <div>
            <CardTitle>Check installation</CardTitle>
            <CardDescription>
              When a visitor&apos;s browser last loaded the chatbot from each address. Open your
              website in a new tab, then refresh this.
            </CardDescription>
          </div>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => void install.refetch()}
            disabled={install.isFetching}
          >
            <RefreshCw className={install.isFetching ? 'h-4 w-4 animate-spin' : 'h-4 w-4'} />
            <span className="ml-1">Refresh</span>
          </Button>
        </CardHeader>
        <CardContent>
          {install.isPending && <p className="text-sm text-muted-foreground">Checking...</p>}
          {install.data?.length === 0 && (
            <p className="text-sm text-muted-foreground">
              You have not added a website address yet. Add one in the Settings tab.
            </p>
          )}
          <ul className="space-y-2">
            {install.data?.map((entry) => (
              <li
                key={entry.origin}
                className="flex items-center justify-between gap-3 rounded-md border border-border px-3 py-2 text-sm"
              >
                <span className="flex min-w-0 items-center gap-2">
                  {entry.last_seen_at ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-green-600" aria-hidden="true" />
                  ) : (
                    <Circle className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
                  )}
                  <span className="truncate font-mono text-xs">{entry.origin}</span>
                </span>
                <span className={entry.last_seen_at ? 'text-green-700' : 'text-muted-foreground'}>
                  {entry.last_seen_at
                    ? `Working - last seen ${timeAgo(entry.last_seen_at)}`
                    : 'Not seen yet'}
                </span>
              </li>
            ))}
          </ul>
        </CardContent>
      </Card>
    </div>
  );
}
