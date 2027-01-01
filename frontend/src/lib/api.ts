/**
 * Thin fetch wrapper around the backend.
 *
 * Three jobs: send the session cookie (`credentials: 'include'`), turn the
 * backend's standard `{error: {code, message, request_id}}` body into a typed
 * ApiError, and bounce the browser to /login on a 401 so an expired session
 * cannot leave the dashboard sitting on stale data.
 */

export interface ApiErrorBody {
  error: {
    code: string;
    message: string;
    request_id: string;
  };
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly requestId: string | null;
  /** Extra fields the backend attached to the error (e.g. document_id on a duplicate). */
  readonly details: Record<string, unknown>;

  constructor(
    status: number,
    code: string,
    message: string,
    requestId: string | null,
    details: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
    this.details = details;
  }
}

/** Where to send the browser on a 401. Exported so tests can assert on it. */
export const LOGIN_PATH = '/login';

/** Paths whose 401 must NOT redirect: they are how we ask "is anyone logged in?" */
const NO_REDIRECT_PATHS = ['/auth/me', '/auth/login', '/auth/signup'];

function isAbsolute(path: string) {
  return /^https?:\/\//.test(path);
}

export function parseErrorBody(status: number, body: unknown): ApiError {
  if (
    body &&
    typeof body === 'object' &&
    'error' in body &&
    body.error &&
    typeof body.error === 'object'
  ) {
    const error = body.error as Partial<ApiErrorBody['error']> & Record<string, unknown>;
    const { code, message, request_id, ...details } = error;
    return new ApiError(
      status,
      code ?? 'unknown_error',
      message ?? 'Something went wrong.',
      request_id ?? null,
      details,
    );
  }
  return new ApiError(status, 'unknown_error', 'Something went wrong.', null);
}

export interface RequestOptions {
  method?: string;
  body?: unknown;
  /** A multipart body, sent as-is. The browser sets the boundary header itself. */
  formData?: FormData;
  /** Skip the automatic redirect even for a path not on the allowlist. */
  redirectOn401?: boolean;
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, formData, redirectOn401 } = options;
  const url = isAbsolute(path) ? path : `/api/v1${path}`;

  // Never set Content-Type for FormData: fetch has to generate the multipart
  // boundary, and an explicit header overrides it with one that has none.
  const headers = body === undefined ? undefined : { 'Content-Type': 'application/json' };

  const response = await fetch(url, {
    method,
    // Without this the browser omits the session cookie and every call is a 401.
    credentials: 'include',
    headers,
    body: formData ?? (body === undefined ? undefined : JSON.stringify(body)),
  });

  if (response.ok) {
    if (response.status === 204) {
      return undefined as T;
    }
    return (await response.json()) as T;
  }

  let parsed: unknown = null;
  try {
    parsed = await response.json();
  } catch {
    // Non-JSON error body (proxy error page, network fault): fall through to the
    // generic ApiError rather than masking the status with a parse failure.
  }
  const error = parseErrorBody(response.status, parsed);

  const shouldRedirect =
    redirectOn401 ??
    (response.status === 401 && !NO_REDIRECT_PATHS.some((p) => path.startsWith(p)));
  if (response.status === 401 && shouldRedirect && typeof window !== 'undefined') {
    window.location.assign(LOGIN_PATH);
  }

  throw error;
}

// --- API shapes -------------------------------------------------------------

export interface TenantSummary {
  id: string;
  name: string;
  role: string;
}

export interface Me {
  user: {
    id: string;
    email: string;
    full_name: string | null;
    email_verified: boolean;
  };
  active_tenant: TenantSummary | null;
  tenants: TenantSummary[];
}

export interface Bot {
  id: string;
  name: string;
  status: string;
  kb_id: string;
  site_key: string;
  allowed_domains: string[];
}

export interface KnowledgeBase {
  id: string;
  name: string;
  active_index_version: number;
}

export interface TenantDetail {
  id: string;
  name: string;
  slug: string;
  vertical: string;
  status: string;
  role: string | null;
}

// --- ingestion ---------------------------------------------------------------

/** Document lifecycle as the API reports it. "processing" is DERIVED (see
 *  documentDisplayStatus) rather than stored: the document row stays "pending"
 *  while its job runs. */
export type DocumentStatus = 'pending' | 'indexed' | 'failed' | 'deleted';

export interface JobSummary {
  id: string;
  type: string;
  status: 'queued' | 'running' | 'succeeded' | 'partial' | 'failed' | 'cancelled';
  document_id?: string | null;
  stats: Record<string, unknown> | null;
  error: string | null;
  /** The message half of the stored "code: message"; already written for a reader. */
  error_message: string | null;
  cancel_requested: boolean;
  /** Coarse progress, written by the worker. The first minute of a crawl without
   *  a sitemap moves no counter at all, and a card reading 0/0/0 reads as stuck. */
  stage: string | null;
  /** Already in the owner's words; the backend owns the wording. */
  stage_label: string | null;
  pages_found: number;
  pages_read: number;
  pages_added: number;
  pages_target: number | null;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
}

/** Counters the crawl task records. Every field is optional: an older job, or one
 *  that failed early, simply has fewer of them. */
export interface CrawlStats {
  discovered?: number;
  fetched_http?: number;
  fetched_browser?: number;
  documents_indexed?: number;
  documents_unchanged?: number;
  duplicates?: number;
  linked_files_queued?: number;
  chunks?: number;
  embedded_tokens?: number;
  skipped_by_reason?: Record<string, number>;
  failed_by_reason?: Record<string, number>;
  linked_files_found?: number;
  over_limit?: number;
  rebuilt_after_final_pass?: number;
  site_info_blocks?: number;
  coverage?: CoverageRow[];
  timings?: {
    pages?: number;
    median_seconds?: number;
    p90_seconds?: number;
    mean_fetch_ms?: number;
    mean_browser_ms?: number;
    mean_extract_ms?: number;
    browser_share?: number;
    browser_pages?: number;
  };
}

/** One row of the Coverage panel: why some pages are not in the chatbot, and what
 *  the owner can do about it. The wording and the action come from the backend so
 *  every client says the same thing. */
export interface CoverageRow {
  label: string;
  bucket: 'skipped' | 'failed';
  action: 'read_more_pages' | 'add_page' | 'retry' | 'upload_files' | null;
  detail: string | null;
  count: number;
}

export interface SourceSummary {
  id: string;
  kb_id: string;
  type: 'file' | 'website';
  url: string | null;
  status: string;
  crawl_config: {
    start_url?: string;
    max_pages?: number;
    include_patterns?: string[];
    exclude_patterns?: string[];
    include_subdomains?: boolean;
  };
  document_count: number;
  /** One definition of each word, shared by the card, the drawer and the API.
   *  The card used to say "78 pages in your chatbot - 63 pages added, some pages
   *  skipped": three numbers counting three different things. */
  web_page_count: number;
  file_count: number;
  skipped_count: number;
  failed_count: number;
  last_synced_at: string | null;
  created_at: string;
  latest_job: JobSummary | null;
}

export type CrawlPageStatus =
  | 'queued'
  | 'fetched'
  | 'indexed'
  | 'skipped'
  | 'duplicate'
  | 'failed'
  | 'blocked';

export interface CrawlPageSummary {
  id: string;
  url: string;
  canonical_url: string | null;
  depth: number;
  status: CrawlPageStatus;
  reason: string | null;
  /** Already in plain words; the backend owns the wording so every client agrees. */
  reason_label: string | null;
  http_status: number | null;
  fetch_method: 'http' | 'browser' | null;
  word_count: number | null;
  document_id: string | null;
  created_at: string;
}

export interface CrawlAccepted {
  source_id: string;
  job_id: string;
  url: string;
  max_pages: number;
  status: string;
}

export interface WebsiteRequest {
  url: string;
  max_pages?: number;
  include_patterns?: string[];
  exclude_patterns?: string[];
  include_subdomains?: boolean;
}

/** The documents page, which carries one extra total the generic Page does not. */
export interface DocumentPage extends Page<DocumentSummary> {
  /** Chunks the bot can answer from: enabled, undeleted documents only. */
  answerable_chunk_count: number;
}

export interface DocumentSummary {
  id: string;
  filename: string | null;
  title: string | null;
  kind: string | null;
  source_type: 'file' | 'website' | null;
  url: string | null;
  size_bytes: number | null;
  status: DocumentStatus;
  chunk_count: number;
  /** False means "in the library but not answered from" - the stale-content switch. */
  enabled: boolean;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentDetail extends DocumentSummary {
  kb_id: string;
  source_id: string;
  latest_job: JobSummary | null;
}

export interface ChunkPreview {
  id: string;
  ordinal: number;
  heading_path: string | null;
  preview: string;
  token_count: number | null;
  page_start: number | null;
  page_end: number | null;
}

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

/** The crawl ledger, plus why the rest of the site is not in the chatbot. */
export interface CrawlPageList extends Page<CrawlPageSummary> {
  coverage: CoverageRow[];
}

/** One chunk in full, behind "Show full text" on a citation card. */
export interface ChunkText {
  chunk_id: string;
  document_id: string;
  title: string | null;
  url: string | null;
  filename: string | null;
  heading_path: string | null;
  page_start: number | null;
  text: string;
  token_count: number | null;
  flags: string[];
  /** Extraction produced text that does not read as language. Shown with a label
   *  rather than hidden: the owner needs to see that a file came out badly. */
  low_quality: boolean;
}

export type Strictness = 'auto' | 'strict' | 'balanced' | 'lenient';

export interface StrictnessResponse {
  strictness: string;
  gate_threshold: number;
  hard_floor: number;
  calibration: {
    gate_threshold?: number;
    hard_floor?: number;
    calibrated_at?: string;
    bands_overlap?: boolean;
    questions_generated?: number;
    embedding_calls?: number;
    groups?: { group: string; n: number; min: number | null; median: number | null; max: number | null }[];
    answerable_below_threshold?: string[];
    off_topic_above_floor?: string[];
  } | null;
}

export interface UploadAccepted {
  document_id: string;
  job_id: string;
  filename: string;
  kind: string;
  size_bytes: number;
  status: string;
}

// --- widget -----------------------------------------------------------------

export type LeadField = 'name' | 'phone' | 'email' | 'course_interest';

export interface WidgetLeadForm {
  enabled: boolean;
  fields: LeadField[];
  /** Empty means "use the default wording". */
  consent_text: string;
}

/** The part of a bot's configuration the Settings tab edits. */
export interface WidgetConfigValues {
  display_name: string;
  logo_url: string | null;
  primary_colour: string;
  position: 'bottom-right' | 'bottom-left';
  welcome_message: string;
  launcher_label: string;
  suggested_questions: string[];
  lead_form: WidgetLeadForm;
  contact_phone: string | null;
  /** What kind of institute this is: it chooses the default welcome message and
   *  suggested questions, which are wrong in different ways for a college and a
   *  coaching class. */
  institute_type: 'college' | 'coaching' | 'training' | 'school' | 'other';
  /** The institute's own name, and the other names its pages use for itself.
   *  Read by retrieval, which substitutes them for "the college" before
   *  embedding - see retrieval/query_rewrite.py. */
  institute_name: string;
  institute_aliases: string[];
}

export interface WidgetSettingsBody {
  config: WidgetConfigValues;
  allowed_domains: string[];
  status: 'draft' | 'live';
}

export interface WidgetSettings extends WidgetSettingsBody {
  bot_id: string;
  /** The knowledge base this bot answers from. Answer strictness is calibrated
   *  per knowledge base, because the thresholds are a property of the corpus. */
  kb_id: string;
  site_key: string;
  institute_name: string;
  /** The exact <script> tag to paste, with this bot's key and the widget's origin. */
  snippet: string;
  /** Where assets such as the logo are served from. */
  widget_origin: string;
  default_consent_text: string;
}

export interface InstallEntry {
  origin: string;
  last_seen_at: string | null;
}

export interface PreviewToken {
  token: string;
  expires_at: string;
  visitor_id: string;
  api_base: string;
  widget_origin: string;
  site_key: string;
}

export interface Lead {
  id: string;
  name: string;
  /** Masked for the viewer role. */
  phone: string;
  email: string | null;
  course_interest: string | null;
  page_url: string | null;
  question_before: string | null;
  created_at: string;
}

export interface LeadPage {
  items: Lead[];
  total: number;
  limit: number;
  offset: number;
}

// --- evaluation ---------------------------------------------------------------

export interface EvalDataset {
  id: string;
  kb_id: string;
  name: string;
  origin: 'generated' | 'manual' | 'mixed';
  created_at: string;
  item_count: number;
  approved_count: number;
}

export interface EvalItem {
  id: string;
  dataset_id: string;
  question: string;
  reference_answer: string | null;
  kind: 'answerable' | 'unanswerable';
  language: 'en' | 'hinglish' | 'hi';
  ref_document_id: string | null;
  ref_quote: string | null;
  approved: boolean;
  origin: 'generated' | 'manual';
  created_at: string;
}

export interface EvalItemPatch {
  question: string;
  reference_answer: string | null;
  kind: EvalItem['kind'];
  language: EvalItem['language'];
  ref_quote: string | null;
  approved: boolean;
}

export interface EvalItemCreate {
  question: string;
  reference_answer?: string | null;
  kind?: EvalItem['kind'];
  language?: EvalItem['language'];
  ref_quote?: string | null;
  approved?: boolean;
}

/** One scored question within a run. */
export interface EvalResultRow {
  item_id: string;
  question: string;
  kind: EvalItem['kind'];
  language: EvalItem['language'];
  reference_answer: string | null;
  answer: string | null;
  answer_status: string | null;
  hit_rank_fused: number | null;
  hit_rank_reranked: number | null;
  metrics: Record<string, unknown>;
  first_token_ms: number | null;
  total_ms: number | null;
  tokens_in: number | null;
  tokens_out: number | null;
  cost_inr: number;
  retrieved: Record<string, unknown>[];
}

export interface EvalRun {
  id: string;
  dataset_id: string;
  label: string;
  status: 'queued' | 'running' | 'succeeded' | 'failed';
  config: Record<string, unknown>;
  git_sha: string | null;
  /** Flat metric names ("reranked.hit@5") plus nested `counts` and `latency`. */
  metrics: Record<string, unknown>;
  cost_inr: number;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  results: EvalResultRow[];
}

export interface EvalComparison {
  a: { id: string; label: string; status: string };
  b: { id: string; label: string; status: string };
  deltas: { metric: string; a: number | null; b: number | null; delta: number | null }[];
  regressions: EvalItemChange[];
  improvements: EvalItemChange[];
  counts: { regressions: number; improvements: number };
}

export interface EvalItemChange {
  item_id: string;
  question: string;
  a_answer: string;
  b_answer: string;
  a_status: string | null;
  b_status: string | null;
}

// --- playground -------------------------------------------------------------

export type AnswerStatus = 'answered' | 'no_info' | 'smalltalk' | 'error' | 'blocked';

export interface Citation {
  n: number;
  document_id: string | null;
  title: string | null;
  url: string | null;
  filename: string | null;
  page_start: number | null;
  heading_path: string | null;
  snippet: string;
  /** The cited chunk, up to 1,000 characters, so "Show more" costs no request. */
  expanded?: string;
  chunk_id?: string | null;
}

/** One retrieved chunk behind an answer, as the debug panel shows it. */
export interface AnswerSource {
  chunk_id: string;
  document_id: string | null;
  title: string | null;
  url: string | null;
  heading_path: string | null;
  filename: string | null;
  snippet: string | null;
  rank: number;
  dense_score: number | null;
  keyword_score: number | null;
  rerank_score: number | null;
  in_context: boolean;
  cited: boolean;
}

export interface ChatMessageRecord {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  condensed_query: string | null;
  answer_status: AnswerStatus | null;
  status_reason: string | null;
  model: string | null;
  prompt_version: string | null;
  tokens_in: number | null;
  tokens_out: number | null;
  cost_inr: number | null;
  /** The model's own time to first token. */
  ttft_ms: number | null;
  /** Request received to first token sent: what the user actually waited. */
  first_token_ms: number | null;
  total_ms: number | null;
  embed_ms: number | null;
  retrieval_ms: number | null;
  rerank_ms: number | null;
  llm_ms: number | null;
  embed_cache_hit: boolean | null;
  /** The knobs behind this answer, so an old answer can be read in context. */
  config_snapshot: Record<string, unknown>;
  created_at: string;
  citations: Citation[];
  sources: AnswerSource[];
}

export interface ConversationSummary {
  id: string;
  bot_id: string;
  channel: string;
  started_at: string;
  last_message_at: string;
  message_count: number;
  preview: string | null;
}

export interface ConversationDetail {
  id: string;
  bot_id: string;
  channel: string;
  started_at: string;
  last_message_at: string;
  messages: ChatMessageRecord[];
}

export interface ScoredChunk {
  chunk_id: string;
  document_id: string;
  title: string | null;
  url: string | null;
  filename: string | null;
  heading_path: string | null;
  page_start: number | null;
  token_count: number | null;
  preview: string;
  dense_rank: number | null;
  keyword_rank: number | null;
  dense_score: number | null;
  keyword_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface SearchDebugResult {
  query: string;
  dense: ScoredChunk[];
  keyword: ScoredChunk[];
  fused: ScoredChunk[];
  reranked: ScoredChunk[];
  embed_ms: number;
  dense_ms: number;
  keyword_ms: number;
  fuse_ms: number;
  rerank_ms: number;
  total_ms: number;
  embed_cache_hit: boolean;
  reranker_model: string;
  rerank_min_score: number;
  best_rerank_score: number | null;
  would_answer: boolean;
  gate_metric: string;
  gate_value: number | null;
  gate_threshold: number;
  keyword_rescue: boolean;
  /** refused / soft / pass. "The model was never called" and "the model was
   *  called and refused by itself" look identical from outside. */
  gate_zone: string;
  gate_floor: number | null;
}

export const api = {
  me: () => apiRequest<Me>('/auth/me'),
  login: (email: string, password: string) =>
    apiRequest<Me>('/auth/login', { method: 'POST', body: { email, password } }),
  signup: (payload: {
    full_name: string;
    email: string;
    password: string;
    institute_name: string;
  }) => apiRequest<Me>('/auth/signup', { method: 'POST', body: payload }),
  logout: () => apiRequest<{ status: string }>('/auth/logout', { method: 'POST' }),
  switchTenant: (tenantId: string) =>
    apiRequest<Me>('/auth/switch-tenant', { method: 'POST', body: { tenant_id: tenantId } }),
  verifyEmail: (token: string) =>
    apiRequest<{ status: string }>('/auth/verify-email', { method: 'POST', body: { token } }),
  resendVerification: () =>
    apiRequest<{ status: string }>('/auth/resend-verification', { method: 'POST' }),
  tenant: () => apiRequest<TenantDetail>('/tenant'),
  bots: () => apiRequest<Bot[]>('/bots'),
  knowledgeBases: () => apiRequest<KnowledgeBase[]>('/knowledge-bases'),

  uploadFile: (kbId: string, file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiRequest<UploadAccepted>(`/knowledge-bases/${kbId}/files`, {
      method: 'POST',
      formData,
    });
  },
  documents: (kbId: string, params: { status?: string; limit?: number; offset?: number } = {}) => {
    const query = new URLSearchParams();
    if (params.status) query.set('status', params.status);
    if (params.limit !== undefined) query.set('limit', String(params.limit));
    if (params.offset !== undefined) query.set('offset', String(params.offset));
    const suffix = query.toString() ? `?${query}` : '';
    return apiRequest<DocumentPage>(`/knowledge-bases/${kbId}/documents${suffix}`);
  },
  document: (documentId: string) => apiRequest<DocumentDetail>(`/documents/${documentId}`),
  setDocumentEnabled: (documentId: string, enabled: boolean) =>
    apiRequest<DocumentSummary>(`/documents/${documentId}`, {
      method: 'PATCH',
      body: { enabled },
    }),
  documentChunks: (documentId: string, limit = 50, offset = 0) =>
    apiRequest<Page<ChunkPreview>>(
      `/documents/${documentId}/chunks?limit=${limit}&offset=${offset}`,
    ),
  deleteDocument: (documentId: string) =>
    apiRequest<void>(`/documents/${documentId}`, { method: 'DELETE' }),
  reindexDocument: (documentId: string) =>
    apiRequest<UploadAccepted>(`/documents/${documentId}/reindex`, { method: 'POST' }),
  job: (jobId: string) => apiRequest<JobSummary>(`/jobs/${jobId}`),

  // --- website sources ---
  sources: (kbId: string) => apiRequest<SourceSummary[]>(`/knowledge-bases/${kbId}/sources`),
  addWebsite: (kbId: string, payload: WebsiteRequest) =>
    apiRequest<CrawlAccepted>(`/knowledge-bases/${kbId}/sources/website`, {
      method: 'POST',
      body: payload,
    }),
  sourcePages: (
    sourceId: string,
    params: { status?: string; limit?: number; offset?: number } = {},
  ) => {
    const query = new URLSearchParams();
    if (params.status) query.set('status', params.status);
    query.set('limit', String(params.limit ?? 200));
    query.set('offset', String(params.offset ?? 0));
    return apiRequest<CrawlPageList>(`/sources/${sourceId}/pages?${query}`);
  },
  recrawl: (sourceId: string, maxPages?: number) =>
    apiRequest<CrawlAccepted>(`/sources/${sourceId}/recrawl`, {
      method: 'POST',
      body: maxPages ? { max_pages: maxPages } : undefined,
    }),
  addSourcePages: (sourceId: string, urls: string[]) =>
    apiRequest<CrawlAccepted>(`/sources/${sourceId}/pages`, {
      method: 'POST',
      body: { urls },
    }),
  chunkText: (chunkId: string) => apiRequest<ChunkText>(`/chunks/${chunkId}`),
  strictness: (kbId: string) =>
    apiRequest<StrictnessResponse>(`/knowledge-bases/${kbId}/strictness`),
  setStrictness: (kbId: string, strictness: Strictness) =>
    apiRequest<StrictnessResponse>(`/knowledge-bases/${kbId}/strictness`, {
      method: 'PUT',
      body: { strictness },
    }),
  recalibrate: (kbId: string) =>
    apiRequest<{ status: string }>(`/knowledge-bases/${kbId}/recalibrate`, { method: 'POST' }),
  cancelJob: (jobId: string) => apiRequest<JobSummary>(`/jobs/${jobId}/cancel`, { method: 'POST' }),
  deleteSource: (sourceId: string) =>
    apiRequest<void>(`/sources/${sourceId}`, { method: 'DELETE' }),

  // --- playground ---
  conversations: (botId: string) =>
    apiRequest<ConversationSummary[]>(`/bots/${botId}/conversations?channel=playground`),
  conversation: (conversationId: string) =>
    apiRequest<ConversationDetail>(`/conversations/${conversationId}`),
  searchDebug: (kbId: string, query: string) =>
    apiRequest<SearchDebugResult>(`/knowledge-bases/${kbId}/search-debug`, {
      method: 'POST',
      body: { query },
    }),

  // --- widget ---
  widgetSettings: (botId: string) => apiRequest<WidgetSettings>(`/bots/${botId}/widget`),
  saveWidgetSettings: (botId: string, body: WidgetSettingsBody) =>
    apiRequest<WidgetSettings>(`/bots/${botId}/widget`, { method: 'PUT', body }),
  uploadWidgetLogo: (botId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return apiRequest<{ logo_url: string }>(`/bots/${botId}/widget/logo`, {
      method: 'POST',
      formData: form,
    });
  },
  widgetInstall: (botId: string) => apiRequest<InstallEntry[]>(`/bots/${botId}/widget/install`),
  widgetPreviewToken: (botId: string) =>
    apiRequest<PreviewToken>(`/bots/${botId}/widget/preview-token`, { method: 'POST' }),
  leads: (limit = 50, offset = 0) => apiRequest<LeadPage>(`/leads?limit=${limit}&offset=${offset}`),

  // --- evaluation (owner/admin) ---
  evalDatasets: (kbId: string) =>
    apiRequest<EvalDataset[]>(`/knowledge-bases/${kbId}/eval/datasets`),
  generateEvalDataset: (kbId: string, body: { n_answerable: number; n_unanswerable: number }) =>
    apiRequest<{ id: string; status: string }>(`/knowledge-bases/${kbId}/eval/datasets/generate`, {
      method: 'POST',
      body,
    }),
  evalItems: (datasetId: string) => apiRequest<EvalItem[]>(`/eval/datasets/${datasetId}/items`),
  updateEvalItem: (itemId: string, body: Partial<EvalItemPatch>) =>
    apiRequest<EvalItem>(`/eval/items/${itemId}`, { method: 'PATCH', body }),
  createEvalItem: (datasetId: string, body: EvalItemCreate) =>
    apiRequest<EvalItem>(`/eval/datasets/${datasetId}/items`, { method: 'POST', body }),
  evalRuns: (datasetId?: string) =>
    apiRequest<EvalRun[]>(`/eval/runs${datasetId ? `?dataset_id=${datasetId}` : ''}`),
  createEvalRun: (body: {
    dataset_id: string;
    label: string;
    config_overrides?: Record<string, unknown>;
    approved_only?: boolean;
  }) => apiRequest<{ id: string; status: string }>('/eval/runs', { method: 'POST', body }),
  evalRun: (runId: string) => apiRequest<EvalRun>(`/eval/runs/${runId}`),
  compareEvalRuns: (a: string, b: string) =>
    apiRequest<EvalComparison>(`/eval/runs/compare?a=${a}&b=${b}`),
};
