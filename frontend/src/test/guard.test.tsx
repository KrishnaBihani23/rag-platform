import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { RedirectIfAuthenticated, RequireAuth } from '@/components/RequireAuth';
import * as apiModule from '@/lib/api';
import { ApiError } from '@/lib/api';

function renderAt(path: string, ui: ReactNode) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, gcTime: 0 } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>{ui}</MemoryRouter>
    </QueryClientProvider>,
  );
}

const routes = (
  <Routes>
    <Route element={<RequireAuth />}>
      <Route path="/" element={<p>Dashboard</p>} />
    </Route>
    <Route element={<RedirectIfAuthenticated />}>
      <Route path="/login" element={<p>Login form</p>} />
    </Route>
  </Routes>
);

const SIGNED_IN: apiModule.Me = {
  user: { id: 'u1', email: 'a@example.com', full_name: 'A', email_verified: true },
  active_tenant: { id: 't1', name: 'Institute A', role: 'owner' },
  tenants: [{ id: 't1', name: 'Institute A', role: 'owner' }],
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe('route guards', () => {
  it('sends an unauthenticated visitor from the dashboard to the login form', async () => {
    vi.spyOn(apiModule.api, 'me').mockRejectedValue(
      new ApiError(401, 'unauthorized', 'Authentication required.', 'req-1'),
    );

    renderAt('/', routes);

    expect(await screen.findByText('Login form')).toBeInTheDocument();
    expect(screen.queryByText('Dashboard')).not.toBeInTheDocument();
  });

  it('keeps an authenticated visitor on the dashboard', async () => {
    vi.spyOn(apiModule.api, 'me').mockResolvedValue(SIGNED_IN);

    renderAt('/', routes);

    expect(await screen.findByText('Dashboard')).toBeInTheDocument();
  });

  it('bounces an authenticated visitor away from /login', async () => {
    vi.spyOn(apiModule.api, 'me').mockResolvedValue(SIGNED_IN);

    renderAt('/login', routes);

    expect(await screen.findByText('Dashboard')).toBeInTheDocument();
    expect(screen.queryByText('Login form')).not.toBeInTheDocument();
  });
});
