import { useMutation, useQuery } from '@tanstack/react-query';
import { ChevronDown, Globe, Loader2, RefreshCw, Trash2, X } from 'lucide-react';
import { useState } from 'react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { api } from '@/lib/api';
import type { CrawlPageStatus, SourceSummary } from '@/lib/api';
import { cn } from '@/lib/utils';
import {
  crawlCounters,
  crawlSummaryLine,
  hostOf,
  isJobRunning,
  websiteErrorMessage,
} from '@/lib/websites';

// --- add a website -----------------------------------------------------------

export function AddWebsiteCard({
  kbId,
  defaultMaxPages,
  onAdded,
}: {
  kbId: string;
  defaultMaxPages: number;
  onAdded: () => void;
}) {
  const [url, setUrl] = useState('');
  const [maxPages, setMaxPages] = useState(String(defaultMaxPages));
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [includePatterns, setIncludePatterns] = useState('');
  const [excludePatterns, setExcludePatterns] = useState('');
  const [includeSubdomains, setIncludeSubdomains] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const add = useMutation({
    mutationFn: () =>
      api.addWebsite(kbId, {
        url: url.trim(),
        max_pages: Number(maxPages) || defaultMaxPages,
        include_patterns: splitPatterns(includePatterns),
        exclude_patterns: splitPatterns(excludePatterns),
        include_subdomains: includeSubdomains,
      }),
    onSuccess: () => {
      setUrl('');
      setError(null);
      onAdded();
    },
    onError: (caught) => setError(websiteErrorMessage(caught)),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Globe className="h-4 w-4" />
          Add a website
        </CardTitle>
        <CardDescription>
          We read the pages of your website and use them to answer questions. We follow robots.txt
          and never sign in anywhere.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && <Alert variant="destructive">{error}</Alert>}

        <form
          className="space-y-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (!url.trim()) {
              setError('Please enter your website address.');
              return;
            }
            add.mutate();
          }}
        >
          <div className="grid gap-4 sm:grid-cols-[1fr_10rem]">
            <div className="space-y-1.5">
              <Label htmlFor="website-url">Website address</Label>
              <Input
                id="website-url"
                placeholder="www.yourinstitute.com"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                autoComplete="url"
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="website-max-pages">Maximum pages</Label>
              <Input
                id="website-max-pages"
                type="number"
                min={1}
                max={defaultMaxPages}
                value={maxPages}
                onChange={(event) => setMaxPages(event.target.value)}
              />
            </div>
          </div>

          <div>
            <button
              type="button"
              className="flex items-center gap-1 text-sm text-muted-foreground hover:text-foreground"
              aria-expanded={advancedOpen}
              onClick={() => setAdvancedOpen((open) => !open)}
            >
              <ChevronDown
                className={cn('h-4 w-4 transition-transform', advancedOpen && 'rotate-180')}
              />
              Advanced
            </button>

            {advancedOpen && (
              <div className="mt-3 space-y-4 rounded-md border border-border p-4">
                <div className="space-y-1.5">
                  <Label htmlFor="include-patterns">Only these pages (optional)</Label>
                  <Input
                    id="include-patterns"
                    placeholder="/courses/*, /admissions/*"
                    value={includePatterns}
                    onChange={(event) => setIncludePatterns(event.target.value)}
                  />
                  <p className="text-xs text-muted-foreground">
                    Comma separated. Leave empty to read the whole website.
                  </p>
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="exclude-patterns">Skip these pages (optional)</Label>
                  <Input
                    id="exclude-patterns"
                    placeholder="/blog/*, /careers/*"
                    value={excludePatterns}
                    onChange={(event) => setExcludePatterns(event.target.value)}
                  />
                </div>
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={includeSubdomains}
                    onChange={(event) => setIncludeSubdomains(event.target.checked)}
                  />
                  Also read subdomains (for example blog.yourinstitute.com)
                </label>
              </div>
            )}
          </div>

          <Button type="submit" disabled={add.isPending}>
            {add.isPending ? 'Adding...' : 'Add website'}
          </Button>
        </form>
      </CardContent>
    </Card>
  );
}

function splitPatterns(value: string): string[] {
  return value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
}

// --- crawl progress ------------------------------------------------------------

function CrawlProgress({ source, onChanged }: { source: SourceSummary; onChanged: () => void }) {
  const job = source.latest_job;
  const cancel = useMutation({
    mutationFn: (jobId: string) => api.cancelJob(jobId),
    onSuccess: onChanged,
  });

  if (!job || !isJobRunning(job)) return null;

  return (
    <div className="rounded-md border border-sky-200 bg-sky-50 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <span className="flex items-center gap-2 text-sm font-medium text-sky-900">
          <Loader2 className="h-4 w-4 animate-spin" />
          Reading {hostOf(source.url)}...
        </span>
        <Button
          size="sm"
          variant="outline"
          disabled={cancel.isPending || job.cancel_requested}
          onClick={() => cancel.mutate(job.id)}
        >
          {job.cancel_requested ? 'Stopping...' : 'Cancel'}
        </Button>
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-3 sm:grid-cols-5">
        {crawlCounters(job.stats).map((counter) => (
          <div key={counter.label}>
            <dt className="text-xs text-sky-900/70">{counter.label}</dt>
            <dd className="text-lg font-semibold tabular-nums text-sky-900">{counter.value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

// --- the pages drawer -------------------------------------------------------------

const PAGE_STATUS_STYLES: Record<CrawlPageStatus, string> = {
  indexed: 'bg-emerald-100 text-emerald-800',
  fetched: 'bg-sky-100 text-sky-800',
  queued: 'bg-slate-100 text-slate-700',
  skipped: 'bg-amber-100 text-amber-900',
  duplicate: 'bg-violet-100 text-violet-800',
  blocked: 'bg-orange-100 text-orange-900',
  failed: 'bg-red-100 text-red-800',
};

const PAGE_FILTERS: { value: string; label: string }[] = [
  { value: '', label: 'All' },
  { value: 'indexed', label: 'Added' },
  { value: 'skipped', label: 'Skipped' },
  { value: 'duplicate', label: 'Duplicates' },
  { value: 'blocked', label: 'Blocked' },
  { value: 'failed', label: 'Failed' },
];

function PagesDrawer({
  source,
  onClose,
  onViewChunks,
}: {
  source: SourceSummary;
  onClose: () => void;
  onViewChunks: (documentId: string) => void;
}) {
  const [filter, setFilter] = useState('');
  const pages = useQuery({
    queryKey: ['source-pages', source.id, filter],
    queryFn: () => api.sourcePages(source.id, { status: filter || undefined }),
  });

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <button type="button" aria-label="Close" className="flex-1 bg-black/30" onClick={onClose} />
      <aside className="flex h-full w-full max-w-2xl flex-col overflow-hidden border-l border-border bg-card shadow-xl">
        <header className="flex items-start justify-between gap-3 border-b border-border p-4">
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold">{hostOf(source.url)}</h2>
            <p className="text-xs text-muted-foreground">
              {pages.data ? `${pages.data.total} pages looked at` : 'Loading...'}
            </p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close pages list">
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex flex-wrap gap-1 border-b border-border p-3">
          {PAGE_FILTERS.map((item) => (
            <button
              key={item.value || 'all'}
              type="button"
              onClick={() => setFilter(item.value)}
              className={cn(
                'rounded-full px-3 py-1 text-xs font-medium',
                filter === item.value
                  ? 'bg-primary text-primary-foreground'
                  : 'bg-secondary text-muted-foreground hover:text-foreground',
              )}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto">
          {pages.isPending && <p className="p-4 text-sm text-muted-foreground">Loading pages...</p>}
          {pages.data?.items.length === 0 && (
            <p className="p-4 text-sm text-muted-foreground">No pages with this status.</p>
          )}
          <ul className="divide-y divide-border">
            {pages.data?.items.map((item) => (
              <li key={item.id} className="flex items-start justify-between gap-3 p-3">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium">{item.url}</p>
                  {item.reason_label && (
                    <p className="mt-0.5 text-xs text-muted-foreground">{item.reason_label}</p>
                  )}
                  {item.word_count ? (
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      {item.word_count} words
                      {item.fetch_method === 'browser' && ' · needed a browser'}
                    </p>
                  ) : null}
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {item.document_id && item.status === 'indexed' && (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => onViewChunks(item.document_id as string)}
                    >
                      View pieces
                    </Button>
                  )}
                  <span
                    className={cn(
                      'inline-flex rounded-full px-2.5 py-0.5 text-xs font-medium capitalize',
                      PAGE_STATUS_STYLES[item.status],
                    )}
                  >
                    {item.status}
                  </span>
                </div>
              </li>
            ))}
          </ul>
        </div>
      </aside>
    </div>
  );
}

// --- the list of websites ----------------------------------------------------------

export function WebsiteList({
  sources,
  canWrite,
  onChanged,
  onViewChunks,
}: {
  sources: SourceSummary[];
  canWrite: boolean;
  onChanged: () => void;
  onViewChunks: (documentId: string) => void;
}) {
  const [viewing, setViewing] = useState<SourceSummary | null>(null);
  const [removing, setRemoving] = useState<SourceSummary | null>(null);
  const [error, setError] = useState<string | null>(null);

  const recrawl = useMutation({
    mutationFn: (sourceId: string) => api.recrawl(sourceId),
    onSuccess: () => {
      setError(null);
      onChanged();
    },
    onError: (caught) => setError(websiteErrorMessage(caught)),
  });

  const remove = useMutation({
    mutationFn: (sourceId: string) => api.deleteSource(sourceId),
    onSuccess: () => {
      setRemoving(null);
      setError(null);
      onChanged();
    },
    onError: (caught) => setError(websiteErrorMessage(caught)),
  });

  if (sources.length === 0) return null;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Your websites</CardTitle>
        <CardDescription>
          {sources.length} website{sources.length === 1 ? '' : 's'} feeding your chatbot.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {error && <Alert variant="destructive">{error}</Alert>}

        {sources.map((source) => {
          const job = source.latest_job;
          const summary = crawlSummaryLine(job);
          return (
            <div key={source.id} className="space-y-3 rounded-md border border-border p-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="flex items-center gap-2 text-sm font-medium">
                    <Globe className="h-4 w-4 shrink-0 text-muted-foreground" />
                    <span className="truncate">{hostOf(source.url)}</span>
                  </p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {source.document_count} page{source.document_count === 1 ? '' : 's'} in your
                    chatbot
                    {summary ? ` · ${summary}` : ''}
                  </p>
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  <Button size="sm" variant="ghost" onClick={() => setViewing(source)}>
                    Pages
                  </Button>
                  {canWrite && (
                    <>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label={`Read ${hostOf(source.url)} again`}
                        disabled={recrawl.isPending || isJobRunning(job)}
                        onClick={() => recrawl.mutate(source.id)}
                      >
                        <RefreshCw className="h-4 w-4" />
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        aria-label={`Remove ${hostOf(source.url)}`}
                        onClick={() => setRemoving(source)}
                      >
                        <Trash2 className="h-4 w-4 text-destructive" />
                      </Button>
                    </>
                  )}
                </div>
              </div>

              <CrawlProgress source={source} onChanged={onChanged} />

              {job?.status === 'failed' && job.error_message && (
                <Alert variant="warning">{job.error_message}</Alert>
              )}
            </div>
          );
        })}
      </CardContent>

      {viewing && (
        <PagesDrawer
          source={viewing}
          onClose={() => setViewing(null)}
          onViewChunks={(documentId) => {
            setViewing(null);
            onViewChunks(documentId);
          }}
        />
      )}

      {removing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
          <div
            role="dialog"
            aria-modal="true"
            className="w-full max-w-md rounded-lg bg-card p-6 shadow-xl"
          >
            <h2 className="text-base font-semibold">Remove this website?</h2>
            <p className="mt-2 text-sm text-muted-foreground">
              Everything we read from{' '}
              <span className="font-medium text-foreground">{hostOf(removing.url)}</span> will be
              removed from your chatbot straight away. You can add it again later.
            </p>
            <div className="mt-6 flex justify-end gap-2">
              <Button
                variant="outline"
                onClick={() => setRemoving(null)}
                disabled={remove.isPending}
              >
                Cancel
              </Button>
              <Button
                variant="destructive"
                onClick={() => remove.mutate(removing.id)}
                disabled={remove.isPending}
              >
                {remove.isPending ? 'Removing...' : 'Remove website'}
              </Button>
            </div>
          </div>
        </div>
      )}
    </Card>
  );
}
