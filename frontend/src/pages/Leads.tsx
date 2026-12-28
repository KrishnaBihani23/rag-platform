/**
 * Leads: the people who asked a counsellor to call them.
 *
 * The product's actual output. A chatbot that answers questions and captures no
 * enquiries has cost the institute money, so this page is where the value shows
 * up - which is why it shows the QUESTION each person asked before leaving their
 * details. "You asked about the weekend batch fee" is a very different phone call
 * from "you enquired on our website".
 *
 * The viewer role sees masked numbers and no email, enforced by the API; this page
 * simply renders what it is given, and hides the export button it could not use.
 */

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Download } from 'lucide-react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useMe } from '@/hooks/useAuth';
import { api } from '@/lib/api';

const PAGE_SIZE = 50;

function shortUrl(url: string | null): string {
  if (!url) return '—';
  try {
    const parsed = new URL(url);
    return parsed.pathname === '/' ? parsed.host : `${parsed.host}${parsed.pathname}`;
  } catch {
    return url;
  }
}

export function LeadsPage() {
  const { data: me } = useMe();
  const role = me?.active_tenant?.role;
  const canExport = role === 'owner' || role === 'admin';
  const [offset, setOffset] = useState(0);

  const leads = useQuery({
    queryKey: ['leads', offset],
    queryFn: () => api.leads(PAGE_SIZE, offset),
  });

  const total = leads.data?.total ?? 0;
  const items = leads.data?.items ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Leads</h1>
          <p className="text-sm text-muted-foreground">
            People who asked a counsellor to contact them from your website chatbot.
          </p>
        </div>
        {canExport && (
          // A plain link rather than a fetch: the browser handles the download,
          // sends the session cookie, and respects the Content-Disposition.
          <a href="/api/v1/leads/export.csv" download>
            <Button type="button" variant="outline" size="sm" disabled={total === 0}>
              <Download className="h-4 w-4" />
              <span className="ml-1">Export CSV</span>
            </Button>
          </a>
        )}
      </div>

      {role === 'viewer' && (
        <Alert>
          Phone numbers are partly hidden for your role. An owner or admin can see the full numbers
          and export them.
        </Alert>
      )}

      <Card>
        <CardHeader>
          <CardTitle>
            {leads.isPending ? 'Loading...' : `${total} lead${total === 1 ? '' : 's'}`}
          </CardTitle>
          <CardDescription>Newest first.</CardDescription>
        </CardHeader>
        <CardContent>
          {leads.isError && <Alert variant="warning">Could not load your leads.</Alert>}

          {!leads.isPending && items.length === 0 && (
            <div className="rounded-md border border-dashed border-border p-8 text-center">
              <p className="font-medium">No leads yet</p>
              <p className="mt-1 text-sm text-muted-foreground">
                When a visitor leaves their details through the chatbot, they will appear here. Make
                sure your chatbot is Live and the enquiry form is turned on in its settings.
              </p>
            </div>
          )}

          {items.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="py-2 pr-4 font-medium">Name</th>
                    <th className="py-2 pr-4 font-medium">Phone</th>
                    <th className="py-2 pr-4 font-medium">Email</th>
                    <th className="py-2 pr-4 font-medium">Interested in</th>
                    <th className="py-2 pr-4 font-medium">Asked before</th>
                    <th className="py-2 pr-4 font-medium">Page</th>
                    <th className="py-2 font-medium">When</th>
                  </tr>
                </thead>
                <tbody>
                  {items.map((lead) => (
                    <tr key={lead.id} className="border-b border-border/60 align-top">
                      <td className="py-3 pr-4 font-medium">{lead.name}</td>
                      <td className="py-3 pr-4 font-mono text-xs tabular-nums">{lead.phone}</td>
                      <td className="py-3 pr-4">{lead.email ?? '—'}</td>
                      <td className="py-3 pr-4">{lead.course_interest ?? '—'}</td>
                      <td className="max-w-[16rem] py-3 pr-4 text-muted-foreground">
                        {lead.question_before ? (
                          <span className="line-clamp-2" title={lead.question_before}>
                            {lead.question_before}
                          </span>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="py-3 pr-4 text-xs text-muted-foreground">
                        {shortUrl(lead.page_url)}
                      </td>
                      <td className="whitespace-nowrap py-3 text-muted-foreground">
                        {new Date(lead.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {total > PAGE_SIZE && (
            <div className="mt-4 flex items-center justify-between text-sm">
              <span className="text-muted-foreground">
                {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
              </span>
              <div className="flex gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={offset === 0}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                >
                  Previous
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={offset + PAGE_SIZE >= total}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                >
                  Next
                </Button>
              </div>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
