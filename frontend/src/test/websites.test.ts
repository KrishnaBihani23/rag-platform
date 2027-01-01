import { describe, expect, it } from 'vitest';

import { ApiError } from '@/lib/api';
import type { JobSummary, SourceSummary } from '@/lib/api';
import {
  anyCrawlRunning,
  crawlCounters,
  crawlStageLine,
  crawlSummaryLine,
  hostOf,
  isJobRunning,
  pagesOverLimit,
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
    stage: null,
    stage_label: null,
    pages_found: 0,
    pages_read: 0,
    pages_added: 0,
    pages_target: null,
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
    web_page_count: 4,
    file_count: 0,
    skipped_count: 0,
    failed_count: 0,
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

  it("reads the counters from the job's own fields, not from stats", () => {
    // `stats` is written only when a crawl FINISHES, so deriving the live
    // counters from it showed 0/0/0 for the whole run. That was the bug.
    const counters = Object.fromEntries(
      crawlCounters(
        job({ status: 'running', pages_found: 40, pages_read: 20, pages_added: 15, stats: null }),
      ).map((counter) => [counter.label, counter.value]),
    );

    expect(counters.Found).toBe(40);
    expect(counters.Read).toBe(20);
    expect(counters.Added).toBe(15);
  });

  it('shows zeroes rather than blanks before anything has happened', () => {
    expect(crawlCounters(null).every((counter) => counter.value === 0)).toBe(true);
  });

  it('says what the crawl is doing before any counter has moved', () => {
    // The first minute of a crawl without a sitemap is robots.txt, a sitemap
    // probe and link discovery: real work that moves no counter at all.
    expect(
      crawlStageLine(
        job({ stage: 'checking_robots', stage_label: "Checking the website's rules\u2026" }),
      ),
    ).toBe("Checking the website's rules\u2026");
    expect(crawlStageLine(null)).toBe('Starting\u2026');
  });

  it('counts pages read against the target once it is reading them', () => {
    expect(
      crawlStageLine(
        job({
          stage: 'reading_pages',
          stage_label: 'Reading pages\u2026',
          pages_read: 23,
          pages_target: 50,
        }),
      ),
    ).toBe('Reading pages (23 of 50)\u2026');
  });

  it('reports how many pages were found but not read', () => {
    expect(pagesOverLimit(job({ stats: { over_limit: 120 } }))).toBe(120);
    expect(pagesOverLimit(job({ stats: null }))).toBe(0);
    expect(pagesOverLimit(null)).toBe(0);
  });
});

describe('crawl summary line', () => {
  it('says nothing while the crawl is still running', () => {
    expect(crawlSummaryLine(source({ latest_job: job({ status: 'running' }) }))).toBeNull();
  });

  it('uses ONE vocabulary: web pages, documents, skipped, failed', () => {
    // The card used to read "78 pages in your chatbot - 63 pages added, some
    // pages skipped": three numbers counting three different things.
    const line = crawlSummaryLine(
      source({
        web_page_count: 52,
        file_count: 9,
        skipped_count: 14,
        failed_count: 3,
        latest_job: job({ status: 'partial' }),
      }),
    );
    expect(line).toBe('52 web pages + 9 documents in your chatbot \u00b7 14 skipped \u00b7 3 failed');
  });

  it('leaves out the counts that are zero', () => {
    const line = crawlSummaryLine(
      source({ web_page_count: 1, file_count: 0, latest_job: job({ status: 'succeeded' }) }),
    );
    expect(line).toBe('1 web page in your chatbot');
  });

  it('says a cancelled crawl kept what it had added', () => {
    const line = crawlSummaryLine(
      source({ web_page_count: 40, latest_job: job({ status: 'cancelled' }) }),
    );
    expect(line).toContain('you stopped this crawl');
  });

  it('shows the backend message for a failed crawl', () => {
    const line = crawlSummaryLine(
      source({
        latest_job: job({
          status: 'failed',
          error: 'cloudflare_challenge: This website blocks automated access.',
          error_message: 'This website blocks automated access.',
        }),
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
