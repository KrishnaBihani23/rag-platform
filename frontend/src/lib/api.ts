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

  constructor(status: number, code: string, message: string, requestId: string | null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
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
    const error = body.error as Partial<ApiErrorBody['error']>;
    return new ApiError(
      status,
      error.code ?? 'unknown_error',
      error.message ?? 'Something went wrong.',
      error.request_id ?? null,
    );
  }
  return new ApiError(status, 'unknown_error', 'Something went wrong.', null);
}

export interface RequestOptions {
  method?: string;
  body?: unknown;
  /** Skip the automatic redirect even for a path not on the allowlist. */
  redirectOn401?: boolean;
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, redirectOn401 } = options;
  const url = isAbsolute(path) ? path : `/api/v1${path}`;

  const response = await fetch(url, {
    method,
    // Without this the browser omits the session cookie and every call is a 401.
    credentials: 'include',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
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
    redirectOn401 ?? (response.status === 401 && !NO_REDIRECT_PATHS.some((p) => path.startsWith(p)));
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
};
