/**
 * Upload rules and the words a non-technical user sees when one is broken.
 *
 * The client-side checks here are a COURTESY, not a control: they save a user
 * from waiting out a 20 MB upload only to be told the file is the wrong kind. The
 * server re-checks everything from the file's own bytes, and it is the server's
 * answer that decides. Nothing here may be relied on for safety.
 */

import { ApiError } from '@/lib/api';
import type { DocumentSummary, JobSummary } from '@/lib/api';

/** Kept in step with the backend's MAX_UPLOAD_MB default. */
export const MAX_UPLOAD_MB = 20;
export const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;

/** What the file picker offers, and what the drop zone accepts. */
export const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md', '.csv'] as const;
export const ACCEPTED_LABEL = 'PDF, Word (.docx), text, Markdown or CSV';

function extensionOf(name: string): string {
  const index = name.lastIndexOf('.');
  return index === -1 ? '' : name.slice(index).toLowerCase();
}

/** A reason the file cannot be sent, or null if it looks fine. */
export function clientSideRejection(file: File): string | null {
  if (file.size === 0) {
    return 'This file is empty.';
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `This file is ${formatBytes(file.size)}, over the ${MAX_UPLOAD_MB} MB limit.`;
  }
  if (
    !ACCEPTED_EXTENSIONS.includes(extensionOf(file.name) as (typeof ACCEPTED_EXTENSIONS)[number])
  ) {
    return `We can only read ${ACCEPTED_LABEL} files.`;
  }
  return null;
}

export function formatBytes(bytes: number | null): string {
  if (bytes === null) return '-';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * The message to show for a failed upload.
 *
 * The backend already writes user-facing messages, so this mostly passes them
 * through; the map exists for the few cases where the dashboard can say something
 * more useful than a generic API client could, and so that an unexpected code
 * never shows a raw error string.
 */
export function uploadErrorMessage(error: unknown): string {
  if (!(error instanceof ApiError)) {
    return 'Upload failed. Please check your connection and try again.';
  }
  switch (error.code) {
    case 'duplicate_document':
      return 'This file is already in your sources.';
    case 'file_too_large':
      return `This file is over the ${MAX_UPLOAD_MB} MB limit.`;
    case 'unsupported_file_type':
      return `We can only read ${ACCEPTED_LABEL} files.`;
    case 'plan_limit_reached':
      return error.message;
    case 'forbidden':
      return 'Your role does not allow uploading files.';
    default:
      return error.message || 'Upload failed. Please try again.';
  }
}

/** Failure reasons worth explaining beyond what the backend stored. */
export function documentErrorMessage(document: DocumentSummary): string | null {
  if (document.status !== 'failed') return null;
  return document.error_message ?? 'We could not process this file.';
}

export type DisplayStatus = 'pending' | 'processing' | 'indexed' | 'failed';

/**
 * What to show in the status column.
 *
 * The document row only ever holds pending/indexed/failed - "processing" is the
 * job's state, not the document's, so it is derived here rather than stored. That
 * keeps a single source of truth for lifecycle in the database and lets the UI
 * distinguish "queued" from "being worked on" without another column.
 */
export function documentDisplayStatus(
  document: DocumentSummary,
  latestJob?: JobSummary | null,
): DisplayStatus {
  if (document.status === 'indexed') return 'indexed';
  if (document.status === 'failed') return 'failed';
  if (latestJob?.status === 'running') return 'processing';
  return 'pending';
}

/** True while anything in the list is still being worked on. Drives polling. */
export function hasWorkInFlight(documents: DocumentSummary[]): boolean {
  return documents.some((document) => document.status === 'pending');
}
