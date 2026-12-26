import { describe, expect, it } from 'vitest';

import { ApiError } from '@/lib/api';
import type { CrawlStats, JobSummary, SourceSummary } from '@/lib/api';
import {
  anyCrawlRunning,
  crawlCounters,
  crawlSummaryLine,
  hostOf,
  isJobRunning,
  sourcesRefetchInterval,
  websiteErrorMessage,
} from '@/lib/websites';

function job(overrides: Partial<JobSummary> = {}): JobSummary {
  return {
    id: 'j1',
    type: 'crawl',
    status: 'running',
    stats: null,
    error: null,
    error_message: null,
    cancel_requested: false,
    started_at: null,
    finished_at: null,
    created_at: '2026-12-26T10:00:00Z',
    ...overrides,
  };
}

function source(overrides: Partial<SourceSummary> = {}): SourceSummary {
  return {
    id: 's1',
    kb_id: 'kb1',
    type: 'website',
    url: 'https://www.sunrise.example/',
    status: 'ready',
    crawl_config: {},
    document_count: 4,
    last_synced_at: null,
    created_at: '2026-12-26T10:00:00Z',
    latest_job: job({ status: 'succeeded' }),
    ...overrides,
  };
}

describe('crawl progress', () => {
  it('treats queued and running as in flight, and nothing else', () => {
    expect(isJobRunning(job({ status: 'queued' }))).toBe(true);
    expect(isJobRunning(job({ status: 'running' }))).toBe(true);
    expect(isJobRunning(job({ status: 'succeeded' }))).toBe(false);
    expect(isJobRunning(job({ status: 'partial' }))).toBe(false);
    expect(isJobRunning(job({ status: 'failed' }))).toBe(false);
    expect(isJobRunning(null)).toBe(false);
  });

  it('polls only while a crawl is running', () => {
    expect(sourcesRefetchInterval([source()])).toBe(false);
    expect(sourcesRefetchInterval([source({ latest_job: job({ status: 'running' }) })])).toBe(3000);
    expect(sourcesRefetchInterval(undefined)).toBe(false);
    expect(sourcesRefetchInterval([])).toBe(false);
  });

  it('reports a running crawl among several finished ones', () => {
    expect(
      anyCrawlRunning([source(), source({ id: 's2', latest_job: job({ status: 'queued' }) })]),
    ).toBe(true);
  });

  it('sums the per-reason breakdowns into the counters', () => {
    const stats: CrawlStats = {
      discovered: 40,
      fetched_http: 18,
      fetched_browser: 2,
      documents_indexed: 15,
      duplicates: 3,
      skipped_by_reason: { thin_content: 2, crawl_trap: 1 },
      failed_by_reason: { http_5xx: 1 },
    };
    const counters = Object.fromEntries(
      crawlCounters(stats).map((counter) => [counter.label, counter.value]),
    );

    expect(counters.Found).toBe(40);
    expect(counters.Read).toBe(20);
    expect(counters.Added).toBe(15);
    // Skipped covers both the per-reason skips and the duplicates.
    expect(counters.Skipped).toBe(6);
    expect(counters.Failed).toBe(1);
  });

  it('shows zeroes rather than blanks before any stats exist', () => {
    expect(crawlCounters(null).every((counter) => counter.value === 0)).toBe(true);
  });
});

describe('crawl summary line', () => {
  it('says nothing while the crawl is still running', () => {
    expect(crawlSummaryLine(job({ status: 'running' }))).toBeNull();
  });

  it('counts added and unchanged pages', () => {
    const line = crawlSummaryLine(
      job({ status: 'succeeded', stats: { documents_indexed: 12, documents_unchanged: 3 } }),
    );
    expect(line).toBe('12 pages added, 3 unchanged');
  });

  it('mentions that a partial crawl skipped something', () => {
    const line = crawlSummaryLine(job({ status: 'partial', stats: { documents_indexed: 1 } }));
    expect(line).toBe('1 page added, some pages skipped');
  });

  it('shows the backend message for a failed crawl', () => {
    const line = crawlSummaryLine(
      job({
        status: 'failed',
        error: 'cloudflare_challenge: This website blocks automated access.',
        error_message: 'This website blocks automated access.',
      }),
    );
    expect(line).toBe('This website blocks automated access.');
  });
});

describe('website error messages', () => {
  it.each([
    ['private_address', /private network/i],
    ['internal_host', /private network/i],
    ['scheme_not_allowed', /http:\/\/ or https:\/\//],
    ['credentials_in_url', /username or password/i],
    ['dns_failed', /could not find/i],
    ['duplicate_source', /already been added/i],
    ['forbidden', /role does not allow/i],
  ])('explains %s without jargon', (code, expected) => {
    const error = new ApiError(400, code, 'raw backend text', 'req-1');
    expect(websiteErrorMessage(error)).toMatch(expected);
  });

  it('passes a plan-limit message through unchanged', () => {
    const error = new ApiError(
      403,
      'plan_limit_reached',
      'Your plan allows 500 pages per website. Reduce the page limit or upgrade your plan.',
      'req-1',
      { max_pages: 500 },
    );
    expect(websiteErrorMessage(error)).toContain('500 pages');
  });

  it('never leaks a raw non-API error', () => {
    expect(websiteErrorMessage(new TypeError('fetch failed'))).toMatch(/check your connection/i);
  });
});

describe('hostOf', () => {
  it('shows the host, which is what a user recognises', () => {
    expect(hostOf('https://www.sunrise.example/courses?a=1')).toBe('www.sunrise.example');
    expect(hostOf(null)).toBe('');
    expect(hostOf('not a url')).toBe('not a url');
  });
});
