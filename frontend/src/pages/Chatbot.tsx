import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  ChevronDown,
  FileText,
  Globe,
  Loader2,
  MessageSquarePlus,
  Search,
  Send,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { useMe } from '@/hooks/useAuth';
import { api } from '@/lib/api';
import type {
  AnswerStatus,
  Citation,
  ChatMessageRecord,
  ScoredChunk,
  SearchDebugResult,
} from '@/lib/api';
import { streamChat } from '@/lib/chatStream';
import { WidgetInstallTab } from '@/pages/widget/WidgetInstallTab';
import { WidgetPreviewTab } from '@/pages/widget/WidgetPreviewTab';
import { WidgetSettingsTab } from '@/pages/widget/WidgetSettingsTab';
import type { ChatStage } from '@/lib/chatStream';
import { cn } from '@/lib/utils';

const MAX_MESSAGE_CHARS = 1000;

/** Plain words for each stage. "Reading" covers reranking, which is the slowest
 *  step and the one that most needs a label the user can understand. */
const STAGE_LABELS: Record<ChatStage, string> = {
  searching: 'Searching your documents…',
  reading: 'Reading the most relevant parts…',
  writing: 'Writing the answer…',
};

interface Turn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  status?: AnswerStatus;
  statusReason?: string | null;
  citations?: Citation[];
  streaming?: boolean;
  /** The stage the server last reported, shown until the first token arrives. */
  stage?: ChatStage;
  /** Filled in after the answer lands, for the "how this was made" panel. */
  record?: ChatMessageRecord;
}

// --- small pieces ------------------------------------------------------------

function StatusBadge({ status, reason }: { status: AnswerStatus; reason?: string | null }) {
  if (status === 'answered' || status === 'smalltalk') return null;
  const label =
    status === 'no_info'
      ? 'No information found'
      : status === 'error'
        ? 'Something went wrong'
        : 'Blocked';
  return (
    <span
      title={reason ?? undefined}
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium',
        status === 'error' ? 'bg-red-100 text-red-800' : 'bg-amber-100 text-amber-900',
      )}
    >
      <AlertCircle className="h-3 w-3" />
      {label}
    </span>
  );
}

function CitationCards({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  return (
    <ul className="mt-3 space-y-2">
      {citations.map((citation) => (
        <li key={citation.n} className="rounded-md border border-border bg-background p-3">
          <div className="flex items-start gap-2">
            <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs font-semibold text-primary">
              {citation.n}
            </span>
            <div className="min-w-0">
              <p className="truncate text-sm font-medium">
                {citation.title ?? citation.filename ?? 'Source'}
              </p>
              <p className="mt-0.5 flex items-center gap-1 text-xs text-muted-foreground">
                {citation.url ? (
                  <>
                    <Globe className="h-3 w-3 shrink-0" />
                    <a
                      href={citation.url}
                      target="_blank"
                      rel="noreferrer noopener"
                      className="truncate underline"
                    >
                      {citation.url}
                    </a>
                  </>
                ) : (
                  <>
                    <FileText className="h-3 w-3 shrink-0" />
                    <span className="truncate">
                      {citation.filename}
                      {citation.page_start ? ` · page ${citation.page_start}` : ''}
                      {citation.heading_path ? ` · ${citation.heading_path}` : ''}
                    </span>
                  </>
                )}
              </p>
              <CitationText citation={citation} />
            </div>
          </div>
        </li>
      ))}
    </ul>
  );
}

/**
 * The cited text, expandable to the whole chunk.
 *
 * A 200-character snippet was not enough to check a number against its own
 * sentence: on a real fee table the amount was visible and the year was not, and
 * the only way to verify it was to leave the dashboard. "Show full text" fetches
 * the complete chunk from a tenant-scoped endpoint, so there is no size limit on
 * what the owner can read.
 */
function CitationText({ citation }: { citation: Citation }) {
  const [open, setOpen] = useState(false);
  const full = useQuery({
    queryKey: ['chunk-text', citation.chunk_id],
    queryFn: () => api.chunkText(citation.chunk_id as string),
    enabled: open && Boolean(citation.chunk_id),
  });

  const body = open && full.data ? full.data.text : (citation.expanded ?? citation.snippet);

  return (
    <div className="mt-1">
      <p className={cn('text-xs text-muted-foreground', !open && 'line-clamp-3')}>{body}</p>
      {open && full.data?.low_quality && (
        <p className="mt-1 text-xs text-amber-700">We couldn't read this part properly.</p>
      )}
      {citation.chunk_id && (
        <button
          type="button"
          className="mt-1 text-xs font-medium text-primary underline"
          onClick={() => setOpen((value) => !value)}
        >
          {open ? 'Show less' : 'Show full text'}
        </button>
      )}
      {open && full.isPending && (
        <p className="mt-1 text-xs text-muted-foreground">Loading the full text...</p>
      )}
    </div>
  );
}

const fmtGate = (value: number | null) => (value === null ? '-' : value.toFixed(3));

/**
 * What the relevance gate did, read out of the answer's config snapshot.
 *
 * Returns null for answers written before the gate recorded itself, and for the
 * paths that never reach it (a greeting is answered without retrieval).
 */
function readGate(snapshot: Record<string, unknown>, statusReason: string | null) {
  const metric = snapshot.gate_metric;
  if (typeof metric !== 'string') return null;
  const num = (key: string) =>
    typeof snapshot[key] === 'number' ? (snapshot[key] as number) : null;
  return {
    metric,
    value: num('gate_value'),
    threshold: num('gate_threshold'),
    floor: num('gate_floor'),
    // refused / soft / pass. Older answers have no zone; they predate it.
    zone: typeof snapshot.gate_zone === 'string' ? snapshot.gate_zone : null,
    keywordRescue: snapshot.keyword_rescue === true,
    // The query that went to the embedder, when generic self-references were
    // substituted for the institute's own name before searching.
    retrievalQuery:
      typeof snapshot.retrieval_query === 'string' ? snapshot.retrieval_query : null,
    // The gate is the only thing that produces this reason. An answer refused
    // for having no citations did reach the model, and saying otherwise here
    // would send someone hunting for a retrieval bug that is not there.
    answered: statusReason !== 'below_relevance_threshold',
  };
}

const GATE_ZONE_TEXT: Record<string, string> = {
  pass: 'Clearly relevant, so the model was asked.',
  soft: 'Borderline, so the model was asked anyway and judged for itself. A wrongly refused enquiry costs far more than a needless question.',
  refused: 'Below the floor, so the model was never called and nothing was spent.',
};

/** Owner/admin only: what produced this answer, and what it cost. */
function HowThisWasMade({ record }: { record: ChatMessageRecord }) {
  const [open, setOpen] = useState(false);
  const usedCount = record.sources.filter((source) => source.in_context).length;
  const gate = readGate(record.config_snapshot, record.status_reason);

  const timings: [string, number | null][] = [
    // first_token_ms is what the user waited; ttft_ms is only the model's share
    // of it. Showing both makes the difference - our own pre-work - visible.
    ['First word (user)', record.first_token_ms],
    ['First word (model)', record.ttft_ms],
    ['Total', record.total_ms],
    ['Question embedding', record.embed_ms],
    ['Search', record.retrieval_ms],
    ['Reranking', record.rerank_ms],
    ['Model', record.llm_ms],
  ];

  return (
    <div className="mt-3">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground"
      >
        <ChevronDown className={cn('h-3.5 w-3.5 transition-transform', open && 'rotate-180')} />
        How this answer was made
      </button>

      {open && (
        <div className="mt-2 space-y-3 rounded-md border border-border bg-secondary/40 p-3 text-xs">
          {record.condensed_query && (
            <div>
              <p className="font-medium">Question we searched for</p>
              <p className="mt-0.5 text-muted-foreground">{record.condensed_query}</p>
            </div>
          )}

          <div>
            <p className="font-medium">Timings</p>
            <dl className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-3">
              {timings.map(([label, value]) => (
                <div key={label} className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">{label}</dt>
                  <dd className="tabular-nums">{value === null ? '-' : `${value} ms`}</dd>
                </div>
              ))}
            </dl>
          </div>

          <div>
            <p className="font-medium">Cost</p>
            <dl className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-4">
              <div className="flex justify-between gap-2">
                <dt className="text-muted-foreground">In</dt>
                <dd className="tabular-nums">{record.tokens_in ?? '-'}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-muted-foreground">Out</dt>
                <dd className="tabular-nums">{record.tokens_out ?? '-'}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-muted-foreground">Cost</dt>
                <dd className="tabular-nums">
                  {record.cost_inr === null ? '-' : `₹${record.cost_inr.toFixed(4)}`}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-muted-foreground">Cache</dt>
                <dd>{record.embed_cache_hit ? 'hit' : 'miss'}</dd>
              </div>
            </dl>
            <p className="mt-1 text-muted-foreground">
              {record.model ?? 'no model call'}
              {record.prompt_version ? ` · prompt ${record.prompt_version}` : ''}
            </p>
          </div>

          {gate && (
            <div>
              <p className="font-medium">Relevance gate</p>
              <p className="mt-0.5 text-muted-foreground">
                {(gate.zone && GATE_ZONE_TEXT[gate.zone]) ??
                  (gate.answered
                    ? 'Passed, so the model was asked.'
                    : 'Not passed, so the model was never called.')}
              </p>
              <dl className="mt-1 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-4">
                <div className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">Measured</dt>
                  <dd>{gate.metric === 'dense' ? 'similarity' : 'rerank score'}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">Value</dt>
                  <dd className="tabular-nums">{fmtGate(gate.value)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">Needs</dt>
                  <dd className="tabular-nums">{fmtGate(gate.threshold)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">Free-refusal floor</dt>
                  <dd className="tabular-nums">{fmtGate(gate.floor)}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-muted-foreground">Keyword rescue</dt>
                  <dd>{gate.keywordRescue ? 'yes' : 'no'}</dd>
                </div>
              </dl>
              {gate.retrievalQuery && (
                <p className="mt-1 text-muted-foreground">
                  Searched for &ldquo;{gate.retrievalQuery}&rdquo;: your institute&rsquo;s own
                  name was put in place of &ldquo;the college&rdquo;, because your pages use
                  the name and a student does not.
                </p>
              )}
              {gate.keywordRescue && (
                <p className="mt-1 text-muted-foreground">
                  The similarity was below the threshold, but the exact words were found in the
                  content, so the question was answered anyway.
                </p>
              )}
            </div>
          )}

          {record.sources.length > 0 && (
            <div>
              <p className="font-medium">
                Pieces considered ({record.sources.length})
                {usedCount < record.sources.length && (
                  <span className="ml-1 font-normal text-muted-foreground">
                    — {usedCount} used, {record.sources.length - usedCount} not
                  </span>
                )}
              </p>
              <ul className="mt-1 space-y-1.5">
                {record.sources.map((source) => (
                  <li
                    key={source.chunk_id}
                    className={cn(
                      'rounded border border-border px-2 py-1.5',
                      // The near misses are dimmed rather than hidden: they are
                      // the answer to "why was the right chunk not used?".
                      !source.in_context && 'opacity-60',
                    )}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <span className="min-w-0 truncate">
                        #{source.rank}{' '}
                        {source.heading_path ??
                          source.title ??
                          source.filename ??
                          source.url ??
                          source.chunk_id}
                      </span>
                      <span className="shrink-0 tabular-nums">
                        {source.rerank_score !== null ? source.rerank_score.toFixed(2) : '-'}
                        {source.cited
                          ? ' · cited'
                          : source.in_context
                            ? ' · in context'
                            : ' · not used'}
                      </span>
                    </div>
                    {source.snippet && (
                      <p className="mt-0.5 line-clamp-2 text-muted-foreground">{source.snippet}</p>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// --- the chat panel -------------------------------------------------------------

function ChatPanel({
  botId,
  canDebug,
  conversationId,
  onConversationStarted,
}: {
  botId: string;
  canDebug: boolean;
  conversationId: string | null;
  onConversationStarted: (id: string) => void;
}) {
  const queryClient = useQueryClient();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Load an existing conversation when one is selected from the sidebar.
  const history = useQuery({
    queryKey: ['conversation', conversationId],
    queryFn: () => api.conversation(conversationId as string),
    enabled: conversationId !== null,
  });

  useEffect(() => {
    if (!history.data) return;
    setTurns(
      history.data.messages.map((message) => ({
        id: message.id,
        role: message.role,
        text: message.content,
        status: message.answer_status ?? undefined,
        statusReason: message.status_reason,
        citations: message.citations,
        record: message.role === 'assistant' ? message : undefined,
      })),
    );
  }, [history.data]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns]);

  // Abort on unmount, which closes the connection and lets the server stop the
  // model call instead of paying for an answer nobody will read.
  useEffect(() => () => abortRef.current?.abort(), []);

  const send = useCallback(async () => {
    const message = draft.trim();
    if (!message || sending) return;

    setError(null);
    setDraft('');
    setSending(true);

    const userTurn: Turn = { id: `local-${Date.now()}`, role: 'user', text: message };
    const assistantTurn: Turn = {
      id: `local-${Date.now()}-a`,
      role: 'assistant',
      text: '',
      streaming: true,
    };
    setTurns((current) => [...current, userTurn, assistantTurn]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        botId,
        { message, conversation_id: conversationId ?? undefined },
        {
          onMeta: (meta) => {
            if (!conversationId) onConversationStarted(meta.conversation_id);
          },
          onStatus: (stage) => {
            setTurns((current) =>
              current.map((turn) => (turn.id === assistantTurn.id ? { ...turn, stage } : turn)),
            );
          },
          onToken: (text) => {
            setTurns((current) =>
              current.map((turn) =>
                turn.id === assistantTurn.id ? { ...turn, text: turn.text + text } : turn,
              ),
            );
          },
          onFinal: (final) => {
            // The streamed text is replaced: citation validation can renumber the
            // markers, or swap the whole answer for the fallback.
            setTurns((current) =>
              current.map((turn) =>
                turn.id === assistantTurn.id
                  ? {
                      ...turn,
                      id: final.message_id,
                      text: final.answer,
                      status: final.answer_status,
                      statusReason: final.status_reason,
                      citations: final.citations,
                      streaming: false,
                    }
                  : turn,
              ),
            );
          },
          onError: (failure) => {
            setTurns((current) =>
              current.map((turn) =>
                turn.id === assistantTurn.id
                  ? { ...turn, text: failure.message, status: 'error', streaming: false }
                  : turn,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not send that message.');
      setTurns((current) => current.filter((turn) => turn.id !== assistantTurn.id));
    } finally {
      setSending(false);
      abortRef.current = null;
      void queryClient.invalidateQueries({ queryKey: ['conversations', botId] });
      if (conversationId) {
        void queryClient.invalidateQueries({ queryKey: ['conversation', conversationId] });
      }
    }
  }, [botId, conversationId, draft, onConversationStarted, queryClient, sending]);

  return (
    <div className="flex min-h-[32rem] flex-col">
      {error && <Alert variant="destructive">{error}</Alert>}

      <div className="flex-1 space-y-4 overflow-y-auto p-1">
        {turns.length === 0 && (
          <div className="rounded-md border border-dashed border-border p-8 text-center">
            <p className="text-sm font-medium">Ask your chatbot a question</p>
            <p className="mt-1 text-sm text-muted-foreground">
              Try &ldquo;What are the fees?&rdquo; or &ldquo;What documents do I need?&rdquo; —
              exactly as a parent would.
            </p>
          </div>
        )}

        {turns.map((turn) =>
          turn.role === 'user' ? (
            <div key={turn.id} className="flex justify-end">
              <p className="max-w-[80%] rounded-lg bg-primary px-3 py-2 text-sm text-primary-foreground">
                {turn.text}
              </p>
            </div>
          ) : (
            <div key={turn.id} className="max-w-[90%]">
              <div className="rounded-lg border border-border bg-card px-3 py-2">
                {turn.status && (
                  <div className="mb-1">
                    <StatusBadge status={turn.status} reason={turn.statusReason} />
                  </div>
                )}
                {turn.streaming && !turn.text && turn.stage ? (
                  <p className="flex items-center gap-1.5 text-sm text-muted-foreground">
                    <Loader2 className="h-3 w-3 animate-spin" />
                    {STAGE_LABELS[turn.stage]}
                  </p>
                ) : (
                  <p className="whitespace-pre-wrap text-sm">
                    {turn.text}
                    {turn.streaming && (
                      <Loader2 className="ml-1 inline h-3 w-3 animate-spin align-middle" />
                    )}
                  </p>
                )}
                {turn.citations && <CitationCards citations={turn.citations} />}
                {canDebug && turn.record && <HowThisWasMade record={turn.record} />}
              </div>
            </div>
          ),
        )}
        <div ref={bottomRef} />
      </div>

      <form
        className="mt-4 flex items-end gap-2 border-t border-border pt-4"
        onSubmit={(event) => {
          event.preventDefault();
          void send();
        }}
      >
        <div className="flex-1">
          <Input
            value={draft}
            onChange={(event) => setDraft(event.target.value.slice(0, MAX_MESSAGE_CHARS))}
            placeholder="Type a question..."
            aria-label="Your question"
            disabled={sending}
          />
          <p className="mt-1 text-right text-xs text-muted-foreground">
            {draft.length}/{MAX_MESSAGE_CHARS}
          </p>
        </div>
        <Button type="submit" disabled={sending || !draft.trim()}>
          {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
          <span className="ml-1">Send</span>
        </Button>
      </form>
    </div>
  );
}

// --- the search debug tab -----------------------------------------------------------

function RankedList({
  title,
  chunks,
  scoreOf,
}: {
  title: string;
  chunks: ScoredChunk[];
  scoreOf: (chunk: ScoredChunk) => string;
}) {
  return (
    <div className="min-w-0">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        {title} ({chunks.length})
      </h3>
      <ol className="mt-2 space-y-2">
        {chunks.length === 0 && <li className="text-xs text-muted-foreground">Nothing found.</li>}
        {chunks.slice(0, 10).map((chunk, index) => (
          <li key={`${chunk.chunk_id}-${index}`} className="rounded border border-border p-2">
            <div className="flex items-start justify-between gap-2">
              <span className="min-w-0 truncate text-xs font-medium">
                {index + 1}. {chunk.heading_path ?? chunk.title ?? 'Untitled'}
              </span>
              <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                {scoreOf(chunk)}
              </span>
            </div>
            <p className="mt-1 line-clamp-3 text-xs text-muted-foreground">{chunk.preview}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

function SearchDebug({ kbId }: { kbId: string }) {
  const [query, setQuery] = useState('');
  const [result, setResult] = useState<SearchDebugResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      setResult(await api.searchDebug(kbId, query.trim()));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Search failed.');
    } finally {
      setRunning(false);
    }
  };

  const fmt = (value: number | null, digits = 3) => (value === null ? '-' : value.toFixed(digits));

  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">
        See what the chatbot finds before it writes anything. No answer is generated, so this costs
        nothing.
      </p>

      <form
        className="flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          void run();
        }}
      >
        <Input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="e.g. 45000 or weekend batch timings"
          aria-label="Search query"
        />
        <Button type="submit" disabled={running || !query.trim()}>
          {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
          <span className="ml-1">Search</span>
        </Button>
      </form>

      {error && <Alert variant="destructive">{error}</Alert>}

      {result && (
        <>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-md bg-secondary/40 p-3 text-xs">
            <span>
              embed {result.embed_ms} ms{result.embed_cache_hit ? ' (cached)' : ''}
            </span>
            <span>dense {result.dense_ms} ms</span>
            <span>keyword {result.keyword_ms} ms</span>
            <span>fuse {result.fuse_ms} ms</span>
            <span>rerank {result.rerank_ms} ms</span>
            <span className="font-medium">total {result.total_ms} ms</span>
            <span className="ml-auto">
              best {fmt(result.best_rerank_score, 2)} / min {result.rerank_min_score} —{' '}
              <span className={result.would_answer ? 'text-emerald-700' : 'text-amber-800'}>
                {result.would_answer ? 'would answer' : 'would say no information'}
              </span>
            </span>
          </div>

          <div className="grid gap-4 lg:grid-cols-4">
            <RankedList title="Dense" chunks={result.dense} scoreOf={(c) => fmt(c.dense_score)} />
            <RankedList
              title="Keyword"
              chunks={result.keyword}
              scoreOf={(c) => fmt(c.keyword_score, 4)}
            />
            <RankedList title="Fused" chunks={result.fused} scoreOf={(c) => fmt(c.rrf_score, 4)} />
            <RankedList
              title="Reranked"
              chunks={result.reranked}
              scoreOf={(c) => fmt(c.rerank_score, 2)}
            />
          </div>
        </>
      )}
    </div>
  );
}

// --- the page ---------------------------------------------------------------------------

export function ChatbotPage() {
  const { data: me } = useMe();
  const canDebug = me?.active_tenant?.role === 'owner' || me?.active_tenant?.role === 'admin';

  type Tab = 'chat' | 'settings' | 'install' | 'preview' | 'debug';
  const [tab, setTab] = useState<Tab>('chat');
  const [conversationId, setConversationId] = useState<string | null>(null);

  const bots = useQuery({ queryKey: ['bots'], queryFn: api.bots });
  const knowledgeBases = useQuery({ queryKey: ['knowledge-bases'], queryFn: api.knowledgeBases });
  const botId = bots.data?.[0]?.id ?? null;
  const kbId = knowledgeBases.data?.[0]?.id ?? null;

  const conversations = useQuery({
    queryKey: ['conversations', botId],
    queryFn: () => api.conversations(botId as string),
    enabled: botId !== null,
  });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">Test your chatbot</h1>
        <p className="text-sm text-muted-foreground">
          Ask the questions your students ask. Every answer shows where it came from.
        </p>
      </div>

      {bots.isPending && <p className="text-sm text-muted-foreground">Loading your chatbot...</p>}
      {!bots.isPending && !botId && (
        <Alert variant="warning">No chatbot has been created for this institute yet.</Alert>
      )}

      {botId && (
        <>
          <div className="flex gap-1 border-b border-border">
            {(
              [
                ['chat', 'Test chat'],
                ['preview', 'Preview'],
                ['settings', 'Settings'],
                ['install', 'Install'],
                ...(canDebug ? [['debug', 'Search debug'] as const] : []),
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={tab === value}
                onClick={() => setTab(value as Tab)}
                className={cn(
                  '-mb-px border-b-2 px-3 py-2 text-sm font-medium',
                  tab === value
                    ? 'border-primary text-primary'
                    : 'border-transparent text-muted-foreground hover:text-foreground',
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {tab === 'chat' ? (
            <div className="grid gap-4 lg:grid-cols-[1fr_16rem]">
              <Card>
                <CardContent className="p-4">
                  <ChatPanel
                    key={conversationId ?? 'new'}
                    botId={botId}
                    canDebug={Boolean(canDebug)}
                    conversationId={conversationId}
                    onConversationStarted={setConversationId}
                  />
                </CardContent>
              </Card>

              <Card className="h-fit">
                <CardHeader className="pb-3">
                  <CardTitle className="text-sm">Conversations</CardTitle>
                  <CardDescription className="text-xs">Your previous test chats.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-2">
                  <Button
                    variant="outline"
                    size="sm"
                    className="w-full"
                    onClick={() => setConversationId(null)}
                  >
                    <MessageSquarePlus className="h-4 w-4" />
                    <span className="ml-1">New conversation</span>
                  </Button>

                  {conversations.data?.length === 0 && (
                    <p className="text-xs text-muted-foreground">Nothing yet.</p>
                  )}
                  <ul className="space-y-1">
                    {conversations.data?.map((conversation) => (
                      <li key={conversation.id}>
                        <button
                          type="button"
                          onClick={() => setConversationId(conversation.id)}
                          className={cn(
                            'w-full rounded-md px-2 py-1.5 text-left text-xs hover:bg-secondary',
                            conversationId === conversation.id && 'bg-secondary',
                          )}
                        >
                          <span className="block truncate font-medium">
                            {conversation.preview ?? 'Conversation'}
                          </span>
                          <span className="block text-muted-foreground">
                            {new Date(conversation.last_message_at).toLocaleString()} ·{' '}
                            {conversation.message_count} messages
                          </span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </CardContent>
              </Card>
            </div>
          ) : tab === 'settings' ? (
            <WidgetSettingsTab botId={botId} canEdit={Boolean(canDebug)} />
          ) : tab === 'install' ? (
            <WidgetInstallTab botId={botId} />
          ) : tab === 'preview' ? (
            <WidgetPreviewTab botId={botId} />
          ) : (
            <Card>
              <CardContent className="p-4">
                {kbId ? (
                  <SearchDebug kbId={kbId} />
                ) : (
                  <p className="text-sm text-muted-foreground">No knowledge base yet.</p>
                )}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
