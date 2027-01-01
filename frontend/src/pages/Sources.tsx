import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, FileText, Globe, Loader2, RefreshCw, Trash2, Upload, X } from 'lucide-react';
import { useCallback, useId, useRef, useState } from 'react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { useMe } from '@/hooks/useAuth';
import { api, type DocumentSummary } from '@/lib/api';
import {
  ACCEPTED_EXTENSIONS,
  ACCEPTED_LABEL,
  MAX_UPLOAD_MB,
  clientSideRejection,
  documentDisplayStatus,
  documentErrorMessage,
  formatBytes,
  hasWorkInFlight,
  uploadErrorMessage,
} from '@/lib/uploads';
import {
  CRAWL_DEFAULT_MAX_PAGES,
  PLAN_MAX_PAGES,
  sourcesRefetchInterval,
} from '@/lib/websites';
import { cn } from '@/lib/utils';
import { AddWebsiteCard, WebsiteList } from '@/components/WebsiteSources';

/** How often to re-check while anything is still being processed. */
const POLL_INTERVAL_MS = 3000;

type UploadState = { phase: 'uploading' } | { phase: 'done' } | { phase: 'error'; message: string };

interface PendingUpload {
  key: string;
  name: string;
  size: number;
  state: UploadState;
}

// --- status badge ------------------------------------------------------------

const STATUS_LABELS: Record<string, string> = {
  pending: 'Pending',
  processing: 'Processing',
  indexed: 'Indexed',
  failed: 'Failed',
};

const STATUS_STYLES: Record<string, string> = {
  pending: 'bg-slate-100 text-slate-700',
  processing: 'bg-sky-100 text-sky-800',
  indexed: 'bg-emerald-100 text-emerald-800',
  failed: 'bg-red-100 text-red-800',
};

function DocumentStatusBadge({ document }: { document: DocumentSummary }) {
  const status = documentDisplayStatus(document);
  const reason = documentErrorMessage(document);
  return (
    <span
      // The reason is a native tooltip: it needs no JavaScript, works on keyboard
      // focus and is read by screen readers, which a custom popover would not be
      // without far more code.
      title={reason ?? undefined}
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium',
        STATUS_STYLES[status],
      )}
    >
      {status === 'processing' && <Loader2 className="h-3 w-3 animate-spin" />}
      {status === 'failed' && <AlertCircle className="h-3 w-3" />}
      {STATUS_LABELS[status]}
    </span>
  );
}

// --- upload area ---------------------------------------------------------------

function UploadArea({ kbId, onUploaded }: { kbId: string; onUploaded: () => void }) {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [uploads, setUploads] = useState<PendingUpload[]>([]);

  const update = useCallback((key: string, state: UploadState) => {
    setUploads((current) => current.map((u) => (u.key === key ? { ...u, state } : u)));
  }, []);

  const send = useCallback(
    async (files: File[]) => {
      // One request per file, sent in parallel: a 415 on one file must not stop
      // the others, and each gets its own row of feedback. The file is carried
      // alongside its tracking entry rather than looked up by index, so the two
      // cannot drift apart.
      const queued = files.map((file, index) => ({
        file,
        entry: {
          key: `${Date.now()}-${index}-${file.name}`,
          name: file.name,
          size: file.size,
          state: { phase: 'uploading' } as UploadState,
        } satisfies PendingUpload,
      }));
      setUploads((current) => [...queued.map((q) => q.entry), ...current]);

      await Promise.all(
        queued.map(async ({ file, entry }) => {
          const rejection = clientSideRejection(file);
          if (rejection) {
            update(entry.key, { phase: 'error', message: rejection });
            return;
          }
          try {
            await api.uploadFile(kbId, file);
            update(entry.key, { phase: 'done' });
          } catch (error) {
            update(entry.key, { phase: 'error', message: uploadErrorMessage(error) });
          }
        }),
      );
      onUploaded();
    },
    [kbId, onUploaded, update],
  );

  const pick = (fileList: FileList | null) => {
    if (fileList && fileList.length > 0) {
      void send(Array.from(fileList));
    }
  };

  return (
    <div className="space-y-3">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          pick(event.dataTransfer.files);
        }}
        className={cn(
          'rounded-lg border-2 border-dashed p-8 text-center transition-colors',
          dragging ? 'border-primary bg-primary/5' : 'border-border bg-card',
        )}
      >
        <Upload className="mx-auto h-8 w-8 text-muted-foreground" />
        <p className="mt-3 text-sm font-medium">Drag your files here</p>
        <p className="mt-1 text-sm text-muted-foreground">
          {ACCEPTED_LABEL} &middot; up to {MAX_UPLOAD_MB} MB each
        </p>
        <div className="mt-4">
          <Button type="button" variant="outline" onClick={() => inputRef.current?.click()}>
            Choose files
          </Button>
          <input
            id={inputId}
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPTED_EXTENSIONS.join(',')}
            className="sr-only"
            aria-label="Choose files to upload"
            onChange={(event) => {
              pick(event.target.files);
              // Reset so re-picking the same file fires onChange again.
              event.target.value = '';
            }}
          />
        </div>
      </div>

      {uploads.length > 0 && (
        <ul className="space-y-2">
          {uploads.map((item) => (
            <li
              key={item.key}
              className="flex items-center justify-between gap-3 rounded-md border border-border bg-card px-3 py-2 text-sm"
            >
              <span className="flex min-w-0 items-center gap-2">
                <FileText className="h-4 w-4 shrink-0 text-muted-foreground" />
                <span className="truncate">{item.name}</span>
                <span className="shrink-0 text-xs text-muted-foreground">
                  {formatBytes(item.size)}
                </span>
              </span>
              {item.state.phase === 'uploading' && (
                <span className="flex shrink-0 items-center gap-1 text-xs text-muted-foreground">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  Uploading...
                </span>
              )}
              {item.state.phase === 'done' && (
                <span className="shrink-0 text-xs text-emerald-700">Uploaded</span>
              )}
              {item.state.phase === 'error' && (
                <span className="shrink-0 text-right text-xs text-destructive">
                  {item.state.message}
                </span>
              )}
            </li>
          ))}
          <li>
            <button
              type="button"
              className="text-xs text-muted-foreground underline"
              onClick={() => setUploads([])}
            >
              Clear this list
            </button>
          </li>
        </ul>
      )}
    </div>
  );
}

// --- chunk drawer ----------------------------------------------------------------

function ChunkDrawer({
  document: doc,
  onClose,
}: {
  document: DocumentSummary;
  onClose: () => void;
}) {
  const chunks = useQuery({
    queryKey: ['document-chunks', doc.id],
    queryFn: () => api.documentChunks(doc.id, 100, 0),
  });

  return (
    <div className="fixed inset-0 z-40 flex justify-end">
      <button type="button" aria-label="Close" className="flex-1 bg-black/30" onClick={onClose} />
      <aside className="flex h-full w-full max-w-xl flex-col overflow-hidden border-l border-border bg-card shadow-xl">
        <header className="flex items-start justify-between gap-3 border-b border-border p-4">
          <div className="min-w-0">
            <h2 className="truncate text-sm font-semibold">{doc.filename ?? 'Document'}</h2>
            <p className="text-xs text-muted-foreground">
              {chunks.data ? `${chunks.data.total} pieces` : 'Loading...'} &middot; what your
              chatbot reads
            </p>
          </div>
          <button type="button" onClick={onClose} aria-label="Close chunk preview">
            <X className="h-5 w-5" />
          </button>
        </header>

        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {chunks.isPending && <p className="text-sm text-muted-foreground">Loading pieces...</p>}
          {chunks.isError && (
            <p className="text-sm text-destructive">Could not load this document&apos;s pieces.</p>
          )}
          {chunks.data?.items.length === 0 && (
            <p className="text-sm text-muted-foreground">
              This document has no pieces yet. It may still be processing.
            </p>
          )}
          {chunks.data?.items.map((chunk) => (
            <article key={chunk.id} className="rounded-md border border-border p-3">
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                <span className="font-medium text-foreground">#{chunk.ordinal + 1}</span>
                {chunk.heading_path && <span className="truncate">{chunk.heading_path}</span>}
                {chunk.token_count !== null && <span>{chunk.token_count} tokens</span>}
                {chunk.page_start !== null && (
                  <span>
                    {chunk.page_start === chunk.page_end
                      ? `page ${chunk.page_start}`
                      : `pages ${chunk.page_start}-${chunk.page_end}`}
                  </span>
                )}
              </div>
              <p className="mt-2 whitespace-pre-wrap text-sm">{chunk.preview}</p>
            </article>
          ))}
        </div>
      </aside>
    </div>
  );
}

function ChunkDrawerById({ documentId, onClose }: { documentId: string; onClose: () => void }) {
  // The pages list only has a document id; the drawer wants the document, so it
  // is fetched here rather than threading the whole row through the pages API.
  const document = useQuery({
    queryKey: ['document', documentId],
    queryFn: () => api.document(documentId),
  });

  if (document.isPending) return null;
  if (!document.data) return null;
  return <ChunkDrawer document={document.data} onClose={onClose} />;
}

// --- delete confirmation ------------------------------------------------------------

function ConfirmDelete({
  document: doc,
  pending,
  onCancel,
  onConfirm,
}: {
  document: DocumentSummary;
  pending: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
      <div
        role="dialog"
        aria-modal="true"
        className="w-full max-w-md rounded-lg bg-card p-6 shadow-xl"
      >
        <h2 className="text-base font-semibold">Remove this file?</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          <span className="font-medium text-foreground">{doc.filename}</span> will be removed from
          your chatbot&apos;s knowledge straight away. You can upload it again later.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button variant="outline" onClick={onCancel} disabled={pending}>
            Cancel
          </Button>
          <Button variant="destructive" onClick={onConfirm} disabled={pending}>
            {pending ? 'Removing...' : 'Remove file'}
          </Button>
        </div>
      </div>
    </div>
  );
}

// --- page ---------------------------------------------------------------------------

export function SourcesPage() {
  const { data: me } = useMe();
  const queryClient = useQueryClient();
  const [viewing, setViewing] = useState<DocumentSummary | null>(null);
  const [viewingDocumentId, setViewingDocumentId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<DocumentSummary | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  // A viewer can see everything and change nothing. The server enforces this; the
  // UI just avoids offering buttons that would only ever return 403.
  const canWrite = me?.active_tenant?.role === 'owner' || me?.active_tenant?.role === 'admin';

  const knowledgeBases = useQuery({ queryKey: ['knowledge-bases'], queryFn: api.knowledgeBases });
  const kbId = knowledgeBases.data?.[0]?.id ?? null;

  const sources = useQuery({
    queryKey: ['sources', kbId],
    queryFn: () => api.sources(kbId as string),
    enabled: kbId !== null,
    // Same rule as the documents list: poll only while a crawl is actually
    // running, and stop the moment it finishes.
    refetchInterval: (query) => sourcesRefetchInterval(query.state.data),
  });
  const websiteSources = (sources.data ?? []).filter((source) => source.type === 'website');

  const documents = useQuery({
    queryKey: ['documents', kbId],
    queryFn: () => api.documents(kbId as string, { limit: 100 }),
    enabled: kbId !== null,
    // Poll only while something is actually being processed, and stop as soon as
    // everything has settled - a dashboard left open all day should not keep one
    // request per 3 seconds going for no reason.
    refetchInterval: (query) =>
      query.state.data && hasWorkInFlight(query.state.data.items) ? POLL_INTERVAL_MS : false,
  });

  const refresh = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['documents', kbId] });
    void queryClient.invalidateQueries({ queryKey: ['sources', kbId] });
  }, [kbId, queryClient]);

  const remove = useMutation({
    mutationFn: (documentId: string) => api.deleteDocument(documentId),
    onSuccess: () => {
      setDeleting(null);
      setActionError(null);
      refresh();
    },
    onError: (error) => setActionError(uploadErrorMessage(error)),
  });

  const reindex = useMutation({
    mutationFn: (documentId: string) => api.reindexDocument(documentId),
    onSuccess: () => {
      setActionError(null);
      refresh();
    },
    onError: (error) => setActionError(uploadErrorMessage(error)),
  });

  const setEnabled = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) =>
      api.setDocumentEnabled(id, enabled),
    onSuccess: () => {
      setActionError(null);
      refresh();
    },
    onError: (error) => setActionError(uploadErrorMessage(error)),
  });

  const items = documents.data?.items ?? [];
  const answerable = documents.data?.answerable_chunk_count ?? 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Sources</h1>
        <p className="text-sm text-muted-foreground">
          Upload your prospectus, fee structure and FAQs. Your chatbot answers from these.
        </p>
      </div>

      {actionError && <Alert variant="destructive">{actionError}</Alert>}

      {knowledgeBases.isError && (
        <Alert variant="destructive">Could not load your knowledge base right now.</Alert>
      )}

      {canWrite && kbId && <UploadArea kbId={kbId} onUploaded={refresh} />}
      {!canWrite && (
        <Alert>
          Your role can view these sources. Ask an owner or admin to add or remove them.
        </Alert>
      )}

      {canWrite && kbId && (
        <AddWebsiteCard
          kbId={kbId}
          defaultMaxPages={CRAWL_DEFAULT_MAX_PAGES}
          planMaxPages={PLAN_MAX_PAGES}
          onAdded={refresh}
        />
      )}

      <WebsiteList
        sources={websiteSources}
        canWrite={canWrite}
        onChanged={refresh}
        onViewChunks={(documentId) => setViewingDocumentId(documentId)}
      />

      <Card>
        <CardHeader>
          <CardTitle>Your files</CardTitle>
          <CardDescription>
            {documents.isPending
              ? 'Loading...'
              : `${items.length} file${items.length === 1 ? '' : 's'} · ${answerable} piece${
                  answerable === 1 ? '' : 's'
                } in your chatbot`}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {documents.isPending && <p className="text-sm text-muted-foreground">Loading files...</p>}
          {documents.isError && (
            <p className="text-sm text-destructive">Could not load your files right now.</p>
          )}
          {!documents.isPending && items.length === 0 && (
            <p className="text-sm text-muted-foreground">
              No files yet. Upload your first document above to get started.
            </p>
          )}

          {items.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[40rem] text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-xs uppercase tracking-wide text-muted-foreground">
                    <th className="py-2 pr-4 font-medium">File</th>
                    <th className="py-2 pr-4 font-medium">Type</th>
                    <th className="py-2 pr-4 font-medium">Size</th>
                    <th className="py-2 pr-4 font-medium">Status</th>
                    <th className="py-2 pr-4 font-medium">Pieces</th>
                    <th className="py-2 pr-4 font-medium">Use in answers</th>
                    <th className="py-2 pr-4 font-medium">Uploaded</th>
                    <th className="py-2 font-medium" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {items.map((document) => (
                    <tr key={document.id}>
                      <td className="max-w-[18rem] py-3 pr-4 font-medium">
                        <span className="flex items-center gap-2">
                          {document.source_type === 'website' ? (
                            <Globe
                              className="h-4 w-4 shrink-0 text-muted-foreground"
                              aria-label="From your website"
                            />
                          ) : (
                            <FileText
                              className="h-4 w-4 shrink-0 text-muted-foreground"
                              aria-label="Uploaded file"
                            />
                          )}
                          <span className="min-w-0 truncate">
                            {document.filename ?? document.title ?? document.url ?? 'Untitled'}
                          </span>
                        </span>
                        {document.source_type === 'website' && document.url && (
                          <span className="mt-0.5 block truncate text-xs text-muted-foreground">
                            {document.url}
                          </span>
                        )}
                      </td>
                      <td className="py-3 pr-4 uppercase text-muted-foreground">
                        {document.source_type === 'website' ? 'page' : (document.kind ?? '-')}
                      </td>
                      <td className="py-3 pr-4 tabular-nums text-muted-foreground">
                        {formatBytes(document.size_bytes)}
                      </td>
                      <td className="py-3 pr-4">
                        <DocumentStatusBadge document={document} />
                      </td>
                      <td className="py-3 pr-4 tabular-nums text-muted-foreground">
                        {document.chunk_count}
                      </td>
                      <td className="py-3 pr-4">
                        <label
                          className="inline-flex cursor-pointer items-center gap-2"
                          title="Turn off for outdated pages such as last year's fees."
                        >
                          <input
                            type="checkbox"
                            className="h-4 w-4 cursor-pointer accent-primary disabled:cursor-not-allowed"
                            checked={document.enabled}
                            disabled={!canWrite || setEnabled.isPending}
                            aria-label={`Use ${document.filename ?? 'this document'} in answers`}
                            onChange={(event) =>
                              setEnabled.mutate({
                                id: document.id,
                                enabled: event.target.checked,
                              })
                            }
                          />
                          <span className="text-xs text-muted-foreground">
                            {document.enabled ? 'On' : 'Off'}
                          </span>
                        </label>
                      </td>
                      <td className="py-3 pr-4 text-muted-foreground">
                        {new Date(document.created_at).toLocaleDateString()}
                      </td>
                      <td className="py-3">
                        <div className="flex items-center justify-end gap-1">
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => setViewing(document)}
                            disabled={document.chunk_count === 0}
                          >
                            View pieces
                          </Button>
                          {canWrite && (
                            <>
                              <Button
                                size="sm"
                                variant="ghost"
                                aria-label={`Re-process ${document.filename ?? 'file'}`}
                                disabled={reindex.isPending}
                                onClick={() => reindex.mutate(document.id)}
                              >
                                <RefreshCw className="h-4 w-4" />
                              </Button>
                              <Button
                                size="sm"
                                variant="ghost"
                                aria-label={`Remove ${document.filename ?? 'file'}`}
                                onClick={() => setDeleting(document)}
                              >
                                <Trash2 className="h-4 w-4 text-destructive" />
                              </Button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>

      {viewing && <ChunkDrawer document={viewing} onClose={() => setViewing(null)} />}
      {viewingDocumentId && (
        <ChunkDrawerById
          documentId={viewingDocumentId}
          onClose={() => setViewingDocumentId(null)}
        />
      )}
      {deleting && (
        <ConfirmDelete
          document={deleting}
          pending={remove.isPending}
          onCancel={() => setDeleting(null)}
          onConfirm={() => remove.mutate(deleting.id)}
        />
      )}
    </div>
  );
}
