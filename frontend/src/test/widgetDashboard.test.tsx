/**
 * Dashboard tests for the widget pages: the leads table (what each role sees) and
 * the install check's wording.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { api } from '@/lib/api';
import type { Lead, LeadPage } from '@/lib/api';
import { timeAgo } from '@/lib/time';
import { LeadsPage } from '@/pages/Leads';

vi.mock('@/hooks/useAuth', () => ({
  useMe: vi.fn(),
}));
import { useMe } from '@/hooks/useAuth';

function asRole(role: 'owner' | 'admin' | 'viewer') {
  vi.mocked(useMe).mockReturnValue({
    data: { active_tenant: { role } },
  } as unknown as ReturnType<typeof useMe>);
}

function renderLeads() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <LeadsPage />
    </QueryClientProvider>,
  );
}

const LEAD: Lead = {
  id: 'l1',
  name: 'Priya Sharma',
  phone: '9876543210',
  email: 'priya@example.com',
  course_interest: 'Full Stack Java',
  page_url: 'https://www.example.com/courses/java',
  question_before: 'What is the weekend batch fee?',
  created_at: '2026-12-28T10:00:00Z',
};

const PAGE: LeadPage = { total: 1, limit: 50, offset: 0, items: [LEAD] };

beforeEach(() => {
  vi.spyOn(api, 'leads').mockResolvedValue(PAGE);
});
afterEach(() => {
  vi.restoreAllMocks();
});

describe('LeadsPage', () => {
  it('shows the question each person asked before leaving their details', async () => {
    asRole('owner');
    renderLeads();
    expect(await screen.findByText('What is the weekend batch fee?')).toBeInTheDocument();
    expect(screen.getByText('Priya Sharma')).toBeInTheDocument();
    expect(screen.getByText('www.example.com/courses/java')).toBeInTheDocument();
  });

  it('offers the CSV export to an owner and to an admin', async () => {
    for (const role of ['owner', 'admin'] as const) {
      asRole(role);
      const { unmount } = renderLeads();
      expect(await screen.findByRole('button', { name: /export csv/i })).toBeInTheDocument();
      unmount();
    }
  });

  it('hides the export from a viewer and explains the masked numbers', async () => {
    asRole('viewer');
    vi.spyOn(api, 'leads').mockResolvedValue({
      ...PAGE,
      items: [{ ...LEAD, phone: '98XXXXXX10', email: null }],
    });
    renderLeads();

    expect(await screen.findByText('98XXXXXX10')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /export csv/i })).not.toBeInTheDocument();
    expect(screen.getByText(/partly hidden for your role/i)).toBeInTheDocument();
    // The full number is nowhere on the page.
    expect(screen.queryByText('9876543210')).not.toBeInTheDocument();
  });

  it('explains what to do when there are no leads yet', async () => {
    asRole('owner');
    vi.spyOn(api, 'leads').mockResolvedValue({ ...PAGE, total: 0, items: [] });
    renderLeads();
    expect(await screen.findByText('No leads yet')).toBeInTheDocument();
    expect(screen.getByText(/enquiry form is turned on/i)).toBeInTheDocument();
  });

  it('does not offer to export when there is nothing to export', async () => {
    asRole('owner');
    vi.spyOn(api, 'leads').mockResolvedValue({ ...PAGE, total: 0, items: [] });
    renderLeads();
    await waitFor(() => expect(screen.getByText('No leads yet')).toBeInTheDocument());
    expect(screen.getByRole('button', { name: /export csv/i })).toBeDisabled();
  });

  it('renders a lead whose details are markup as text', async () => {
    // A lead's name is typed by a stranger on a public website.
    asRole('owner');
    vi.spyOn(api, 'leads').mockResolvedValue({
      ...PAGE,
      items: [{ ...LEAD, name: '<img src=x onerror=alert(1)>' }],
    });
    const { container } = renderLeads();
    expect(await screen.findByText('<img src=x onerror=alert(1)>')).toBeInTheDocument();
    expect(container.querySelector('img')).toBeNull();
  });
});

describe('timeAgo', () => {
  const now = Date.parse('2026-12-28T12:00:00Z');

  it.each([
    ['2026-12-28T11:59:40Z', 'just now'],
    ['2026-12-28T11:59:00Z', '1 minute ago'],
    ['2026-12-28T11:30:00Z', '30 minutes ago'],
    ['2026-12-28T11:00:00Z', '1 hour ago'],
    ['2026-12-28T06:00:00Z', '6 hours ago'],
    ['2026-12-27T12:00:00Z', '1 day ago'],
    ['2026-12-21T12:00:00Z', '7 days ago'],
  ])('%s is %s', (iso, expected) => {
    expect(timeAgo(iso, now)).toBe(expected);
  });

  it('never goes negative for a timestamp slightly in the future', () => {
    expect(timeAgo('2026-12-28T12:00:05Z', now)).toBe('just now');
  });
});
