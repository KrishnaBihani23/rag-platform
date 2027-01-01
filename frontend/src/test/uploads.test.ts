import { describe, expect, it } from 'vitest';

import { ApiError } from '@/lib/api';
import type { DocumentSummary, JobSummary } from '@/lib/api';
import {
  MAX_UPLOAD_BYTES,
  MAX_UPLOAD_MB,
  clientSideRejection,
  documentDisplayStatus,
  formatBytes,
  hasWorkInFlight,
  uploadErrorMessage,
} from '@/lib/uploads';

function fakeFile(name: string, size: number): File {
  // jsdom's File does not let `size` be set directly, so it is stubbed on the
  // instance - the helpers only read `name` and `size`.
  const file = new File([''], name);
  Object.defineProperty(file, 'size', { value: size });
  return file;
}

function doc(overrides: Partial<DocumentSummary> = {}): DocumentSummary {
  return {
    id: 'd1',
    filename: 'prospectus.pdf',
    title: 'prospectus.pdf',
    kind: 'pdf',
    size_bytes: 1024,
    source_type: 'file',
    url: null,
    status: 'pending',
    enabled: true,
    chunk_count: 0,
    error_code: null,
    error_message: null,
    created_at: '2026-12-25T10:00:00Z',
    updated_at: '2026-12-25T10:00:00Z',
    ...overrides,
  };
}

function job(status: JobSummary['status']): JobSummary {
  return {
    id: 'j1',
    type: 'upload',
    status,
    document_id: 'd1',
    stats: null,
    error: null,
    error_message: null,
    cancel_requested: false,
    // An upload has no stages: those belong to a crawl, which is the only job
    // whose first minute is invisible work.
    stage: null,
    stage_label: null,
    pages_found: 0,
    pages_read: 0,
    pages_added: 0,
    pages_target: null,
    started_at: null,
    finished_at: null,
    created_at: '2026-12-25T10:00:00Z',
  };
}

describe('client-side upload checks', () => {
  it('accepts a normal file of a supported type', () => {
    expect(clientSideRejection(fakeFile('prospectus.pdf', 2048))).toBeNull();
    expect(clientSideRejection(fakeFile('fees.CSV', 500))).toBeNull();
  });

  it('rejects an unsupported extension', () => {
    const reason = clientSideRejection(fakeFile('photo.jpg', 2048));
    expect(reason).toMatch(/PDF/);
  });

  it('rejects a file over the size limit before it is sent', () => {
    const reason = clientSideRejection(fakeFile('huge.pdf', MAX_UPLOAD_BYTES + 1));
    expect(reason).toContain(`${MAX_UPLOAD_MB} MB`);
  });

  it('rejects an empty file', () => {
    expect(clientSideRejection(fakeFile('empty.txt', 0))).toBe('This file is empty.');
  });
});

describe('upload error messages', () => {
  it.each([
    ['duplicate_document', /already in your sources/i],
    ['file_too_large', /20 MB/],
    ['unsupported_file_type', /PDF/],
    ['forbidden', /role does not allow/i],
  ])('explains %s in plain words', (code, expected) => {
    const error = new ApiError(400, code, 'raw backend message', 'req-1');
    expect(uploadErrorMessage(error)).toMatch(expected);
  });

  it('passes the backend message through for a plan limit', () => {
    const error = new ApiError(
      403,
      'plan_limit_reached',
      'Your plan allows 1000 documents. Delete a document or upgrade your plan to add more.',
      'req-1',
      { max_documents: 1000 },
    );
    expect(uploadErrorMessage(error)).toContain('1000 documents');
  });

  it('never surfaces a raw non-API error', () => {
    expect(uploadErrorMessage(new TypeError('fetch failed'))).toMatch(/check your connection/i);
  });
});

describe('document status display', () => {
  it('derives "processing" from the running job, not the document row', () => {
    // The document row stays "pending" while its job runs, so the distinction
    // between queued and in-progress comes from the job.
    expect(documentDisplayStatus(doc({ status: 'pending' }), job('queued'))).toBe('pending');
    expect(documentDisplayStatus(doc({ status: 'pending' }), job('running'))).toBe('processing');
  });

  it('reports a finished document from its own status', () => {
    expect(documentDisplayStatus(doc({ status: 'indexed' }), job('succeeded'))).toBe('indexed');
    expect(documentDisplayStatus(doc({ status: 'failed' }), job('failed'))).toBe('failed');
  });
});

describe('polling', () => {
  it('polls only while something is unfinished', () => {
    expect(hasWorkInFlight([doc({ status: 'pending' })])).toBe(true);
    expect(hasWorkInFlight([doc({ status: 'indexed' }), doc({ status: 'failed' })])).toBe(false);
    expect(hasWorkInFlight([])).toBe(false);
  });
});

describe('formatBytes', () => {
  it('scales the unit to the size', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2 KB');
    expect(formatBytes(5 * 1024 * 1024)).toBe('5.0 MB');
    expect(formatBytes(null)).toBe('-');
  });
});
