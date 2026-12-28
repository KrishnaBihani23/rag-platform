import {
  BarChart3,
  Bot as BotIcon,
  LayoutDashboard,
  MessagesSquare,
  UserPlus,
  Settings,
  FileStack,
  LogOut,
  Menu,
  X,
} from 'lucide-react';
import { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { useLogout, useMe, useResendVerification, useSwitchTenant } from '@/hooks/useAuth';
import { cn } from '@/lib/utils';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/sources', label: 'Sources', icon: FileStack },
  { to: '/chatbot', label: 'Chatbot', icon: BotIcon },
  { to: '/leads', label: 'Leads', icon: UserPlus },
  { to: '/conversations', label: 'Conversations', icon: MessagesSquare },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/settings', label: 'Settings', icon: Settings },
];

function EmailVerificationBanner() {
  const resend = useResendVerification();
  return (
    <Alert variant="warning" className="flex flex-wrap items-center justify-between gap-3">
      <span>
        Your email is not verified yet. Verify it to publish your chatbot.
        {resend.isSuccess && <strong className="ml-1">Verification email sent.</strong>}
        {resend.isError && <strong className="ml-1">Could not send right now.</strong>}
      </span>
      <Button
        size="sm"
        variant="outline"
        onClick={() => resend.mutate()}
        disabled={resend.isPending || resend.isSuccess}
      >
        {resend.isPending ? 'Sending...' : 'Resend email'}
      </Button>
    </Alert>
  );
}

function TenantSwitcher() {
  const { data: me } = useMe();
  const switchTenant = useSwitchTenant();

  // Only worth showing when there is actually something to switch between.
  if (!me || me.tenants.length <= 1) {
    return null;
  }

  return (
    <select
      aria-label="Switch institute"
      className="h-9 rounded-md border border-input bg-card px-2 text-sm"
      value={me.active_tenant?.id ?? ''}
      disabled={switchTenant.isPending}
      onChange={(event) => switchTenant.mutate(event.target.value)}
    >
      {me.tenants.map((tenant) => (
        <option key={tenant.id} value={tenant.id}>
          {tenant.name}
        </option>
      ))}
    </select>
  );
}

function UserMenu() {
  const { data: me } = useMe();
  const logout = useLogout();
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);

  if (!me) return null;

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="menu"
        aria-expanded={open}
        className="flex h-9 items-center gap-2 rounded-md border border-input bg-card px-3 text-sm hover:bg-secondary"
      >
        <span className="max-w-[12rem] truncate">{me.user.full_name ?? me.user.email}</span>
      </button>

      {open && (
        <div
          role="menu"
          className="absolute right-0 z-20 mt-2 w-56 rounded-md border border-border bg-card p-1 shadow-md"
        >
          <div className="px-3 py-2 text-xs text-muted-foreground">{me.user.email}</div>
          <button
            type="button"
            role="menuitem"
            className="flex w-full items-center gap-2 rounded-sm px-3 py-2 text-left text-sm hover:bg-secondary"
            onClick={() =>
              logout.mutate(undefined, { onSuccess: () => navigate('/login', { replace: true }) })
            }
          >
            <LogOut className="h-4 w-4" />
            {logout.isPending ? 'Signing out...' : 'Sign out'}
          </button>
        </div>
      )}
    </div>
  );
}

export function AppShell() {
  const { data: me } = useMe();
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="min-h-screen bg-background">
      <div className="flex">
        <aside
          className={cn(
            'fixed inset-y-0 left-0 z-30 w-60 border-r border-border bg-card transition-transform md:static md:translate-x-0',
            sidebarOpen ? 'translate-x-0' : '-translate-x-full',
          )}
        >
          <div className="flex h-16 items-center justify-between border-b border-border px-4">
            <span className="text-sm font-semibold">RAG Platform</span>
            <button
              type="button"
              className="md:hidden"
              aria-label="Close navigation"
              onClick={() => setSidebarOpen(false)}
            >
              <X className="h-5 w-5" />
            </button>
          </div>
          <nav className="space-y-1 p-3">
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  cn(
                    'flex items-center gap-3 rounded-md px-3 py-2 text-sm font-medium transition-colors',
                    isActive
                      ? 'bg-primary/10 text-primary'
                      : 'text-muted-foreground hover:bg-secondary hover:text-foreground',
                  )
                }
              >
                <Icon className="h-4 w-4" />
                {label}
              </NavLink>
            ))}
          </nav>
        </aside>

        <div className="flex min-w-0 flex-1 flex-col">
          <header className="flex h-16 items-center justify-between gap-3 border-b border-border bg-card px-4">
            <div className="flex min-w-0 items-center gap-3">
              <button
                type="button"
                className="md:hidden"
                aria-label="Open navigation"
                onClick={() => setSidebarOpen(true)}
              >
                <Menu className="h-5 w-5" />
              </button>
              <span className="truncate text-sm font-semibold">
                {me?.active_tenant?.name ?? 'No institute selected'}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <TenantSwitcher />
              <UserMenu />
            </div>
          </header>

          <main className="min-w-0 flex-1 space-y-6 p-4 md:p-6">
            {me && !me.user.email_verified && <EmailVerificationBanner />}
            <Outlet />
          </main>
        </div>
      </div>
    </div>
  );
}
