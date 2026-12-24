# Dashboard (frontend)

Vite + React + TypeScript + Tailwind + React Router + TanStack Query. The UI an
institute owner signs in to.

## Running it

Everything runs in Docker; no host Node install is needed.

```
./dev.ps1 fe-dev      # or: make fe-dev
```

Then open http://localhost:5173.

The Vite dev server proxies `/api` to the `api` container, so the browser only
ever sees one origin. Session cookies are therefore same-origin in development:
no CORS preflight, no `SameSite=None`. `DASHBOARD_ORIGIN` in `.env` must match
the origin the browser uses (`http://localhost:5173`), because the backend
rejects state-changing requests from any other Origin.

## Checks

```
./dev.ps1 fe-test     # lint + typecheck + unit tests
./dev.ps1 fe-build    # production build
```

## Layout

- `src/lib/api.ts` - fetch wrapper: sends cookies, parses the backend's
  `{error: {code, message, request_id}}` shape, redirects to `/login` on 401.
- `src/hooks/useAuth.ts` - `/auth/me` as the single source of truth for identity.
- `src/components/RequireAuth.tsx` - route guards in both directions.
- `src/components/AppShell.tsx` - sidebar, top bar, tenant switcher, verification
  banner, user menu.
- `src/components/ui/` - small shadcn/ui-style primitives, vendored rather than
  pulled in with the CLI.
