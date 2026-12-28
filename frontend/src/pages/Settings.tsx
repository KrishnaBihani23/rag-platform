/**
 * Settings, of which "Answer quality" is the part that exists.
 *
 * The evaluation tooling lives behind the settings nav rather than beside the
 * playground on purpose: the playground answers "is this answer good?", and this
 * answers "is the bot good?". They are different questions asked at different
 * times, and putting a 40-question run one click away from the chat box invites
 * someone to start one by accident - each run costs real money.
 *
 * Owner/admin only, matching the API. Generating a dataset and running an
 * evaluation both spend the tenant's budget, and the results expose chunk text.
 */

import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertCircle,
  Check,
  ChevronDown,
  Loader2,
  Pencil,
  Play,
  RefreshCw,
  Sparkles,
} from 'lucide-react';

import { api } from '@/lib/api';
import type { EvalDataset, EvalItem, EvalRun, EvalComparison, EvalResultRow } from '@/lib/api';
import { useMe } from '@/hooks/useAuth';
import { cn } from '@/lib/utils';

// --- small helpers -----------------------------------------------------------

/** Metrics arrive as a flat bag of unknowns; read one as a number or null. */
function metric(metrics: Record<string, unknown>, name: string): number | null {
  const value = metrics[name];
  return typeof value === 'number' ? value : null;
}

function formatMetric(value: number | null, digits = 3): string {
  return value === null ? '—' : value.toFixed(digits);
}

function formatMs(value: number | null): string {
  return value === null ? '—' : `${Math.round(value)} ms`;
}

/** The nested `latency` block, read defensively. */
function latency(run: EvalRun, name: string): number | null {
  const block = run.metrics['latency'];
  if (block && typeof block === 'object') {
    const value = (block as Record<string, unknown>)[name];
    if (typeof value === 'number') return value;
  }
  return null;
}

function counts(run: EvalRun): Record<string, number> {
  const block = run.metrics['counts'];
  return block && typeof block === 'object' ? (block as Record<string, number>) : {};
}

const STATUS_STYLES: Record<EvalRun['status'], string> = {
  queued: 'bg-secondary text-secondary-foreground',
  running: 'bg-blue-100 text-blue-800',
  succeeded: 'bg-green-100 text-green-800',
  failed: 'bg-red-100 text-red-800',
};

function RunBadge({ status }: { status: EvalRun['status'] }) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium',
        STATUS_STYLES[status],
      )}
    >
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin" />}
      {status}
    </span>
  );
}

// --- the items review table ----------------------------------------------------

/**
 * Reviewing generated questions. The approve toggle is the point: a generated
 * "unanswerable" item that the knowledge base in fact answers would penalise the
 * bot for being right, so nothing generated counts until a person has looked.
 */
function ItemsTable({ datasetId }: { datasetId: string }) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState<{ question: string; reference_answer: string }>({
    question: '',
    reference_answer: '',
  });

  const items = useQuery({
    queryKey: ['eval-items', datasetId],
    queryFn: () => api.evalItems(datasetId),
  });

  const update = useMutation({
    mutationFn: ({ id, body }: { id: string; body: Record<string, unknown> }) =>
      api.updateEvalItem(id, body),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['eval-items', datasetId] });
      void queryClient.invalidateQueries({ queryKey: ['eval-datasets'] });
      setEditing(null);
    },
  });

  if (items.isLoading) {
    return (
      <p className="flex items-center gap-2 p-4 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading questions…
      </p>
    );
  }
  if (!items.data?.length) {
    return (
      <p className="p-4 text-sm text-muted-foreground">
        No questions yet. Generation runs in the background — refresh in a minute.
      </p>
    );
  }

  const unapproved = items.data.filter((item) => !item.approved).length;

  return (
    <div className="mt-3">
      {unapproved > 0 && (
        <p className="mb-2 flex items-center gap-1.5 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-900">
          <AlertCircle className="h-3.5 w-3.5 shrink-0" />
          {unapproved} question{unapproved === 1 ? '' : 's'} need review. Generated “unanswerable”
          questions are guesses about what your documents leave out — approve only the ones that are
          genuinely unanswerable.
        </p>
      )}

      <div className="overflow-x-auto rounded-md border border-border">
        <table className="w-full text-sm">
          <thead className="bg-secondary/50 text-left text-xs uppercase text-muted-foreground">
            <tr>
              <th className="px-3 py-2 font-medium">Question</th>
              <th className="px-3 py-2 font-medium">Expected answer</th>
              <th className="px-3 py-2 font-medium">Kind</th>
              <th className="px-3 py-2 font-medium">Lang</th>
              <th className="px-3 py-2 font-medium">Approved</th>
              <th className="px-3 py-2" />
            </tr>
          </thead>
          <tbody>
            {items.data.map((item: EvalItem) => (
              <tr key={item.id} className="border-t border-border align-top">
                <td className="max-w-xs px-3 py-2">
                  {editing === item.id ? (
                    <textarea
                      className="w-full rounded border border-border p-1 text-sm"
                      rows={2}
                      value={draft.question}
                      onChange={(event) =>
                        setDraft((current) => ({ ...current, question: event.target.value }))
                      }
                    />
                  ) : (
                    item.question
                  )}
                </td>
                <td className="max-w-xs px-3 py-2 text-muted-foreground">
                  {editing === item.id ? (
                    <textarea
                      className="w-full rounded border border-border p-1 text-sm"
                      rows={2}
                      value={draft.reference_answer}
                      onChange={(event) =>
                        setDraft((current) => ({
                          ...current,
                          reference_answer: event.target.value,
                        }))
                      }
                    />
                  ) : (
                    (item.reference_answer ?? '—')
                  )}
                </td>
                <td className="whitespace-nowrap px-3 py-2">
                  <span
                    className={cn(
                      'rounded-full px-2 py-0.5 text-xs',
                      item.kind === 'unanswerable'
                        ? 'bg-amber-100 text-amber-900'
                        : 'bg-secondary text-secondary-foreground',
                    )}
                  >
                    {item.kind === 'unanswerable' ? 'should refuse' : 'answerable'}
                  </span>
                </td>
                <td className="px-3 py-2 text-xs uppercase text-muted-foreground">
                  {item.language}
                </td>
                <td className="px-3 py-2">
                  <button
                    type="button"
                    aria-label={item.approved ? 'Unapprove' : 'Approve'}
                    onClick={() =>
                      update.mutate({ id: item.id, body: { approved: !item.approved } })
                    }
                    className={cn(
                      'flex h-5 w-5 items-center justify-center rounded border',
                      item.approved
                        ? 'border-green-600 bg-green-600 text-white'
                        : 'border-border bg-background',
                    )}
                  >
                    {item.approved && <Check className="h-3 w-3" />}
                  </button>
                </td>
                <td className="whitespace-nowrap px-3 py-2 text-right">
                  {editing === item.id ? (
                    <div className="flex gap-1">
                      <button
                        type="button"
                        className="rounded bg-primary px-2 py-1 text-xs text-primary-foreground"
                        onClick={() =>
                          update.mutate({
                            id: item.id,
                            body: {
                              question: draft.question,
                              reference_answer: draft.reference_answer || null,
                            },
                          })
                        }
                      >
                        Save
                      </button>
                      <button
                        type="button"
                        className="rounded border border-border px-2 py-1 text-xs"
                        onClick={() => setEditing(null)}
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      aria-label="Edit"
                      className="text-muted-foreground hover:text-foreground"
                      onClick={() => {
                        setEditing(item.id);
                        setDraft({
                          question: item.question,
                          reference_answer: item.reference_answer ?? '',
                        });
                      }}
                    >
                      <Pencil className="h-3.5 w-3.5" />
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// --- one run's results -----------------------------------------------------------

/** The metrics that answer "is the bot good?", as plain numbers. */
function RunMetrics({ run }: { run: EvalRun }) {
  const rows: [string, string][] = [
    [
      'Found the right source (top 5, after reranking)',
      formatMetric(metric(run.metrics, 'reranked.hit@5')),
    ],
    [
      'Found the right source (top 5, before reranking)',
      formatMetric(metric(run.metrics, 'fused.hit@5')),
    ],
    ['Found it first', formatMetric(metric(run.metrics, 'reranked.hit@1'))],
    ['Ranking quality (MRR@10)', formatMetric(metric(run.metrics, 'reranked.mrr@10'))],
    ['Grounded in its sources (faithfulness)', formatMetric(metric(run.metrics, 'faithfulness'))],
    [
      'Answered the question asked (relevancy)',
      formatMetric(metric(run.metrics, 'answer_relevancy')),
    ],
    ['Useful context (precision)', formatMetric(metric(run.metrics, 'context_precision'))],
    ['Enough context (recall)', formatMetric(metric(run.metrics, 'context_recall'))],
    ['Answered when it could', formatMetric(metric(run.metrics, 'answered'))],
    ['Refused when it should', formatMetric(metric(run.metrics, 'correct_refusal'))],
    ['Cited a source', formatMetric(metric(run.metrics, 'citation_rate'))],
    ['Got the numbers right', formatMetric(metric(run.metrics, 'numeric_fact_check'))],
  ];

  const itemCounts = counts(run);

  return (
    <div className="space-y-3">
      <dl className="grid grid-cols-1 gap-x-6 gap-y-1 sm:grid-cols-2">
        {rows.map(([label, value]) => (
          <div key={label} className="flex items-baseline justify-between gap-2 py-0.5 text-sm">
            <dt className="text-muted-foreground">{label}</dt>
            <dd className="shrink-0 font-medium tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>

      <div className="flex flex-wrap gap-x-6 gap-y-1 border-t border-border pt-2 text-xs text-muted-foreground">
        <span>
          {itemCounts.items ?? 0} questions ({itemCounts.answerable ?? 0} answerable,{' '}
          {itemCounts.unanswerable ?? 0} should-refuse)
        </span>
        <span>first word p50 {formatMs(latency(run, 'first_token_ms_p50'))}</span>
        <span>p95 {formatMs(latency(run, 'first_token_ms_p95'))}</span>
        <span>₹{run.cost_inr.toFixed(4)}</span>
        {itemCounts.errors ? (
          <span className="text-red-700">{itemCounts.errors} errors</span>
        ) : null}
      </div>
    </div>
  );
}

/**
 * The questions it did worst on. This is the part anyone actually acts on: an
 * aggregate says the bot got worse, and this says which answers to read.
 */
function WorstAnswers({ results }: { results: EvalResultRow[] }) {
  const scored = results.map((row) => {
    const faith = metric(row.metrics as Record<string, unknown>, 'faithfulness');
    const refusalOk = metric(row.metrics as Record<string, unknown>, 'correct_refusal');
    const hit = row.hit_rank_reranked;
    // One ordering over three different failures: an ungrounded answer, a missed
    // retrieval, and a refusal that should not have happened.
    let severity = 0;
    const reasons: string[] = [];
    if (row.kind === 'unanswerable' && refusalOk === 0) {
      severity += 3;
      reasons.push('answered something it has no source for');
    }
    if (row.kind === 'answerable' && hit === null) {
      severity += 2;
      reasons.push('never retrieved the right source');
    }
    if (faith !== null && faith < 0.8) {
      severity += 1 + (1 - faith);
      reasons.push(`weakly grounded (${faith.toFixed(2)})`);
    }
    return { row, severity, reasons };
  });

  const worst = scored
    .filter((entry) => entry.severity > 0)
    .sort((a, b) => b.severity - a.severity);

  if (!worst.length) {
    return (
      <p className="text-sm text-muted-foreground">
        Nothing failed in this run — every answerable question retrieved a relevant source and every
        should-refuse question was refused.
      </p>
    );
  }

  return (
    <ul className="space-y-2">
      {worst.slice(0, 10).map(({ row, reasons }) => (
        <li key={row.item_id} className="rounded-md border border-border p-3 text-sm">
          <p className="font-medium">{row.question}</p>
          <p className="mt-1 text-xs text-amber-900">{reasons.join(' · ')}</p>
          <p className="mt-1 line-clamp-3 text-xs text-muted-foreground">
            {row.answer || '(no answer)'}
          </p>
          {row.reference_answer && (
            <p className="mt-1 text-xs text-muted-foreground">
              <span className="font-medium">Expected:</span> {row.reference_answer}
            </p>
          )}
        </li>
      ))}
    </ul>
  );
}

function RunDetail({ runId }: { runId: string }) {
  const [open, setOpen] = useState(true);
  const run = useQuery({
    queryKey: ['eval-run', runId],
    queryFn: () => api.evalRun(runId),
    // A queued or running evaluation finishes on its own schedule; poll until it
    // does rather than making someone hit refresh.
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === 'queued' || status === 'running' ? 5000 : false;
    },
  });

  if (run.isLoading) {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading run…
      </p>
    );
  }
  if (!run.data) return null;

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <h3 className="font-medium">{run.data.label}</h3>
        <RunBadge status={run.data.status} />
        {run.data.git_sha && (
          <code className="text-xs text-muted-foreground">{run.data.git_sha.slice(0, 8)}</code>
        )}
      </div>

      {run.data.status === 'succeeded' ? (
        <>
          <RunMetrics run={run.data} />

          <div>
            <button
              type="button"
              aria-expanded={open}
              onClick={() => setOpen((value) => !value)}
              className="flex items-center gap-1 text-sm font-medium"
            >
              <ChevronDown className={cn('h-4 w-4 transition-transform', open && 'rotate-180')} />
              Worst answers
            </button>
            {open && (
              <div className="mt-2">
                <WorstAnswers results={run.data.results} />
              </div>
            )}
          </div>
        </>
      ) : (
        <p className="text-sm text-muted-foreground">
          {run.data.status === 'failed'
            ? 'This run failed. Check the worker logs.'
            : 'Running — this page updates itself.'}
        </p>
      )}
    </div>
  );
}

// --- comparing two runs ------------------------------------------------------------

function CompareRuns({ runs }: { runs: EvalRun[] }) {
  const finished = runs.filter((run) => run.status === 'succeeded');
  const [a, setA] = useState<string>('');
  const [b, setB] = useState<string>('');

  const comparison = useQuery<EvalComparison>({
    queryKey: ['eval-compare', a, b],
    queryFn: () => api.compareEvalRuns(a, b),
    enabled: Boolean(a && b && a !== b),
  });

  if (finished.length < 2) {
    return (
      <p className="text-sm text-muted-foreground">
        Two finished runs are needed to compare. Run the same dataset again after changing
        something.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <select
          aria-label="Run A"
          className="rounded border border-border bg-background px-2 py-1"
          value={a}
          onChange={(event) => setA(event.target.value)}
        >
          <option value="">Before…</option>
          {finished.map((run) => (
            <option key={run.id} value={run.id}>
              {run.label}
            </option>
          ))}
        </select>
        <span className="text-muted-foreground">→</span>
        <select
          aria-label="Run B"
          className="rounded border border-border bg-background px-2 py-1"
          value={b}
          onChange={(event) => setB(event.target.value)}
        >
          <option value="">After…</option>
          {finished.map((run) => (
            <option key={run.id} value={run.id}>
              {run.label}
            </option>
          ))}
        </select>
      </div>

      {comparison.data && (
        <div className="space-y-3">
          <div className="overflow-x-auto rounded-md border border-border">
            <table className="w-full text-sm">
              <thead className="bg-secondary/50 text-left text-xs uppercase text-muted-foreground">
                <tr>
                  <th className="px-3 py-2 font-medium">Metric</th>
                  <th className="px-3 py-2 text-right font-medium">Before</th>
                  <th className="px-3 py-2 text-right font-medium">After</th>
                  <th className="px-3 py-2 text-right font-medium">Change</th>
                </tr>
              </thead>
              <tbody>
                {comparison.data.deltas
                  .filter((delta) => delta.delta !== null && Math.abs(delta.delta) > 1e-9)
                  .map((delta) => (
                    <tr key={delta.metric} className="border-t border-border">
                      <td className="px-3 py-1.5">{delta.metric}</td>
                      <td className="px-3 py-1.5 text-right tabular-nums">
                        {formatMetric(delta.a)}
                      </td>
                      <td className="px-3 py-1.5 text-right tabular-nums">
                        {formatMetric(delta.b)}
                      </td>
                      <td
                        className={cn(
                          'px-3 py-1.5 text-right tabular-nums',
                          (delta.delta ?? 0) < 0 ? 'text-red-700' : 'text-green-700',
                        )}
                      >
                        {(delta.delta ?? 0) > 0 ? '+' : ''}
                        {formatMetric(delta.delta)}
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <p className="text-sm font-medium text-red-800">
                Regressions ({comparison.data.counts.regressions})
              </p>
              <ul className="mt-1 space-y-1 text-xs text-muted-foreground">
                {comparison.data.regressions.map((change) => (
                  <li key={change.item_id}>{change.question}</li>
                ))}
                {!comparison.data.regressions.length && <li>None.</li>}
              </ul>
            </div>
            <div>
              <p className="text-sm font-medium text-green-800">
                Improvements ({comparison.data.counts.improvements})
              </p>
              <ul className="mt-1 space-y-1 text-xs text-muted-foreground">
                {comparison.data.improvements.map((change) => (
                  <li key={change.item_id}>{change.question}</li>
                ))}
                {!comparison.data.improvements.length && <li>None.</li>}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// --- the page ----------------------------------------------------------------------

function AnswerQuality() {
  const queryClient = useQueryClient();
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const bots = useQuery({ queryKey: ['bots'], queryFn: api.bots });
  const kbId = bots.data?.[0]?.kb_id ?? null;

  const datasets = useQuery({
    queryKey: ['eval-datasets', kbId],
    queryFn: () => api.evalDatasets(kbId as string),
    enabled: Boolean(kbId),
  });

  const runs = useQuery({
    queryKey: ['eval-runs', datasetId],
    queryFn: () => api.evalRuns(datasetId ?? undefined),
    enabled: Boolean(datasetId),
  });

  const generate = useMutation({
    mutationFn: () =>
      api.generateEvalDataset(kbId as string, { n_answerable: 40, n_unanswerable: 10 }),
    onSuccess: (created) => {
      setDatasetId(created.id);
      void queryClient.invalidateQueries({ queryKey: ['eval-datasets', kbId] });
    },
    onError: (caught) => setError(caught instanceof Error ? caught.message : 'Could not start.'),
  });

  const startRun = useMutation({
    mutationFn: () =>
      api.createEvalRun({
        dataset_id: datasetId as string,
        label: `Run ${new Date().toLocaleString()}`,
        approved_only: true,
      }),
    onSuccess: (created) => {
      setRunId(created.id);
      void queryClient.invalidateQueries({ queryKey: ['eval-runs', datasetId] });
    },
    onError: (caught) => setError(caught instanceof Error ? caught.message : 'Could not start.'),
  });

  const selected = datasets.data?.find((dataset) => dataset.id === datasetId) ?? null;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold">Answer quality</h2>
        <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
          Ask your chatbot a fixed set of questions and score the answers, so a change to how it
          searches or writes can be judged on evidence rather than on a hunch. Each run costs money
          — one model call per question, plus the scoring.
        </p>
      </div>

      {error && (
        <p className="flex items-center gap-1.5 rounded-md bg-red-50 px-3 py-2 text-sm text-red-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          {error}
        </p>
      )}

      {/* datasets */}
      <section className="rounded-lg border border-border bg-card p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-medium">Question sets</h3>
          <button
            type="button"
            disabled={!kbId || generate.isPending}
            onClick={() => {
              setError(null);
              generate.mutate();
            }}
            className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
          >
            {generate.isPending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Sparkles className="h-3.5 w-3.5" />
            )}
            Generate questions
          </button>
        </div>

        {datasets.isLoading && (
          <p className="mt-3 flex items-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" /> Loading…
          </p>
        )}

        {datasets.data?.length === 0 && (
          <p className="mt-3 text-sm text-muted-foreground">
            No question sets yet. “Generate questions” reads your documents and writes about 40
            questions a parent would ask, plus 10 it should refuse.
          </p>
        )}

        <ul className="mt-3 space-y-1">
          {datasets.data?.map((dataset: EvalDataset) => (
            <li key={dataset.id}>
              <button
                type="button"
                onClick={() => {
                  setDatasetId(dataset.id);
                  setRunId(null);
                }}
                className={cn(
                  'flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-sm',
                  datasetId === dataset.id
                    ? 'border-primary bg-primary/5'
                    : 'border-border hover:bg-secondary/40',
                )}
              >
                <span className="min-w-0 truncate">{dataset.name}</span>
                <span className="shrink-0 text-xs text-muted-foreground">
                  {dataset.approved_count}/{dataset.item_count} approved
                </span>
              </button>
            </li>
          ))}
        </ul>
      </section>

      {/* items + run */}
      {selected && (
        <section className="rounded-lg border border-border bg-card p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-medium">Review questions</h3>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => void queryClient.invalidateQueries({ queryKey: ['eval-items'] })}
                className="inline-flex items-center gap-1.5 rounded-md border border-border px-3 py-1.5 text-sm"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh
              </button>
              <button
                type="button"
                disabled={startRun.isPending || selected.approved_count === 0}
                onClick={() => {
                  setError(null);
                  startRun.mutate();
                }}
                className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm text-primary-foreground disabled:opacity-50"
                title={
                  selected.approved_count === 0 ? 'Approve at least one question first' : undefined
                }
              >
                {startRun.isPending ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                Run evaluation
              </button>
            </div>
          </div>
          <ItemsTable datasetId={selected.id} />
        </section>
      )}

      {/* runs */}
      {datasetId && (
        <section className="rounded-lg border border-border bg-card p-4">
          <h3 className="font-medium">Runs</h3>
          <ul className="mt-3 space-y-1">
            {runs.data?.map((run) => (
              <li key={run.id}>
                <button
                  type="button"
                  onClick={() => setRunId(run.id)}
                  className={cn(
                    'flex w-full items-center justify-between gap-2 rounded-md border px-3 py-2 text-left text-sm',
                    runId === run.id
                      ? 'border-primary bg-primary/5'
                      : 'border-border hover:bg-secondary/40',
                  )}
                >
                  <span className="min-w-0 truncate">{run.label}</span>
                  <RunBadge status={run.status} />
                </button>
              </li>
            ))}
            {runs.data?.length === 0 && (
              <li className="text-sm text-muted-foreground">No runs yet.</li>
            )}
          </ul>

          {runId && (
            <div className="mt-4 border-t border-border pt-4">
              <RunDetail runId={runId} />
            </div>
          )}

          {runs.data && runs.data.length >= 2 && (
            <div className="mt-4 border-t border-border pt-4">
              <h3 className="font-medium">Compare two runs</h3>
              <div className="mt-2">
                <CompareRuns runs={runs.data} />
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export function SettingsPage() {
  const { data: me } = useMe();
  const role = me?.active_tenant?.role;
  const canEvaluate = role === 'owner' || role === 'admin';

  return (
    <div className="mx-auto w-full max-w-5xl p-6">
      <h1 className="text-xl font-semibold">Settings</h1>

      <div className="mt-6">
        {canEvaluate ? (
          <AnswerQuality />
        ) : (
          <p className="text-sm text-muted-foreground">
            Answer quality tools are available to owners and admins.
          </p>
        )}
      </div>
    </div>
  );
}
