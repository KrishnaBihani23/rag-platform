/**
 * Website-source helpers: wording and small derivations shared by the UI.
 *
 * The reason WORDING lives on the backend (`reason_label`), so every client says
 * the same thing; this file only covers what the dashboard adds on top - the
 * errors the API returns for a bad URL, and the counters worth showing while a
 * crawl runs.
 */

import { ApiError } from '@/lib/api';
import type { CrawlStats, JobSummary, SourceSummary } from '@/lib/api';

/** A job that is still doing something, so the UI should keep polling. */
export function isJobRunning(job: JobSummary | null | undefined): boolean {
  return job?.status === 'queued' || job?.status === 'running';
}

export function anyCrawlRunning(sources: SourceSummary[]): boolean {
  return sources.some((source) => isJobRunning(source.latest_job));
}

/**
 * What to tell the user when adding a website fails.
 *
 * The private-address case is the one worth special wording: the backend's
 * message is already clear, but a customer who pasted an intranet URL needs to
 * understand it is not a bug.
 */
export function websiteErrorMessage(error: unknown): string {
  if (!(error instanceof ApiError)) {
    return 'Could not add this website. Please check your connection and try again.';
  }
  switch (error.code) {
    case 'private_address':
    case 'internal_host':
      return 'That address is on a private network, so we cannot reach it. Please use a public website address.';
    case 'scheme_not_allowed':
      return 'Please enter a web address starting with http:// or https://';
    case 'credentials_in_url':
      return 'Please enter the address without a username or password.';
    case 'port_not_allowed':
      return 'Please enter a standard web address, without a port number.';
    case 'dns_failed':
      return 'We could not find that web address. Please check the spelling.';
    case 'invalid_url':
      return 'That does not look like a web address.';
    case 'duplicate_source':
      return 'This website has already been added.';
    case 'plan_limit_reached':
    case 'crawl_already_running':
      return error.message;
    case 'forbidden':
      return 'Your role does not allow adding websites.';
    default:
      return error.message || 'Could not add this website. Please try again.';
  }
}

/**
 * What the Add-website form offers.
 *
 * NOT the plan ceiling. Defaulting to the ceiling meant an owner who wanted
 * thirty pages started a five-hundred-page crawl, watched it appear to do
 * nothing, and cancelled it. Mirrors CRAWL_DEFAULT_MAX_PAGES on the backend.
 */
export const CRAWL_DEFAULT_MAX_PAGES = 50;

/**
 * The highest page limit the field will accept.
 *
 * The real ceiling is the tenant's plan, and the backend refuses anything above
 * it with a message naming the actual number - which is the check that matters.
 * This is only the input's `max` attribute, so a number larger than any current
 * plan is the right kind of wrong: the form never blocks a limit the plan would
 * have allowed.
 */
export const PLAN_MAX_PAGES = 5000;

export interface CrawlCounter {
  label: string;
  value: number;
}

/**
 * The counters shown while a crawl runs.
 *
 * Read from the JOB's own fields rather than derived from `stats`, because
 * `stats` is only written when the crawl finishes: during the run it is null, so
 * every counter showed 0 for the whole crawl. That is the bug this replaces.
 */
export function crawlCounters(job: JobSummary | null | undefined): CrawlCounter[] {
  return [
    { label: 'Found', value: job?.pages_found ?? 0 },
    { label: 'Read', value: job?.pages_read ?? 0 },
    { label: 'Added', value: job?.pages_added ?? 0 },
  ];
}

/**
 * What the card says a crawl is doing, in the owner's words.
 *
 * "Reading pages (23 of 50)" rather than "reading_pages": the stage label comes
 * from the backend so every client agrees, and the numbers are appended here
 * because only the frontend knows how much room it has.
 */
export function crawlStageLine(job: JobSummary | null | undefined): string {
  if (!job) return 'Starting\u2026';
  const label = job.stage_label ?? 'Working\u2026';
  if (job.stage === 'reading_pages' && job.pages_target) {
    return `Reading pages (${job.pages_read} of ${job.pages_target})\u2026`;
  }
  return label;
}

/**
 * A short status line for a finished crawl, in ONE vocabulary.
 *
 * The card used to read "78 pages in your chatbot - 63 pages added, some pages
 * skipped": three numbers counting three different things and a fourth that was
 * not a number at all. Now every word means exactly one thing - see
 * crawler/coverage.py, which defines them once for the card, the drawer and the
 * API alike.
 */
export function crawlSummaryLine(source: SourceSummary): string | null {
  const job = source.latest_job;
  if (!job || isJobRunning(job)) return null;
  if (job.status === 'failed') {
    return job.error_message ?? 'This crawl did not finish.';
  }

  const parts: string[] = [];
  const pages = source.web_page_count;
  const files = source.file_count;
  parts.push(`${pages} web page${pages === 1 ? '' : 's'}`);
  if (files) parts.push(`${files} document${files === 1 ? '' : 's'}`);
  let line = `${parts.join(' + ')} in your chatbot`;
  if (source.skipped_count) line += ` \u00b7 ${source.skipped_count} skipped`;
  if (source.failed_count) line += ` \u00b7 ${source.failed_count} failed`;
  if (job.status === 'cancelled') line += ' \u00b7 you stopped this crawl';
  return line;
}

/** How many more pages were found but not read, if any. */
export function pagesOverLimit(job: JobSummary | null | undefined): number {
  const stats = (job?.stats ?? {}) as CrawlStats;
  return stats.over_limit ?? 0;
}

/** Median seconds per page and the browser's share of it, when measured. */
export function crawlSpeedLine(job: JobSummary | null | undefined): string | null {
  const stats = (job?.stats ?? {}) as CrawlStats;
  const timings = stats.timings;
  if (!timings?.median_seconds) return null;
  const browser = timings.browser_pages ?? 0;
  const base = `${timings.median_seconds.toFixed(1)}s per page`;
  return browser ? `${base} \u00b7 ${browser} needed a browser` : base;
}

export function hostOf(url: string | null): string {
  if (!url) return '';
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

/** How often to re-check a running crawl. Matches the documents list. */
export const CRAWL_POLL_INTERVAL_MS = 3000;

/**
 * Polling interval for the sources list, or false to stop.
 *
 * Lives here rather than beside the component because a file that exports both a
 * component and a plain function breaks React Fast Refresh.
 */
export function sourcesRefetchInterval(sources: SourceSummary[] | undefined): number | false {
  return sources && anyCrawlRunning(sources) ? CRAWL_POLL_INTERVAL_MS : false;
}
