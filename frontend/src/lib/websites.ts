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

export interface CrawlCounter {
  label: string;
  value: number;
}

/** The counters shown on the progress card, in the order a user reads them. */
export function crawlCounters(stats: CrawlStats | null | undefined): CrawlCounter[] {
  const safe = stats ?? {};
  const sum = (record?: Record<string, number>) =>
    Object.values(record ?? {}).reduce((total, value) => total + value, 0);
  return [
    { label: 'Found', value: safe.discovered ?? 0 },
    { label: 'Read', value: (safe.fetched_http ?? 0) + (safe.fetched_browser ?? 0) },
    { label: 'Added', value: safe.documents_indexed ?? 0 },
    { label: 'Skipped', value: sum(safe.skipped_by_reason) + (safe.duplicates ?? 0) },
    { label: 'Failed', value: sum(safe.failed_by_reason) },
  ];
}

/** A short status line for a finished crawl. */
export function crawlSummaryLine(job: JobSummary | null | undefined): string | null {
  if (!job || isJobRunning(job)) return null;
  const stats = (job.stats ?? {}) as CrawlStats;
  const added = stats.documents_indexed ?? 0;
  const unchanged = stats.documents_unchanged ?? 0;

  if (job.status === 'failed') {
    return job.error_message ?? 'This crawl did not finish.';
  }
  const parts = [`${added} page${added === 1 ? '' : 's'} added`];
  if (unchanged) parts.push(`${unchanged} unchanged`);
  if (job.status === 'partial') parts.push('some pages skipped');
  return parts.join(', ');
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
export function sourcesRefetchInterval(
  sources: SourceSummary[] | undefined,
): number | false {
  return sources && anyCrawlRunning(sources) ? CRAWL_POLL_INTERVAL_MS : false;
}
