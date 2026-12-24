import { Navigate, Outlet, useLocation } from 'react-router-dom';

import { useMe } from '@/hooks/useAuth';

function FullPageSpinner({ label }: { label: string }) {
  return (
    <div className="flex min-h-screen items-center justify-center">
      <p className="text-sm text-muted-foreground">{label}</p>
    </div>
  );
}

/** Unauthenticated visitors are sent to /login, remembering where they wanted to go. */
export function RequireAuth() {
  const { data: me, isPending } = useMe();
  const location = useLocation();

  if (isPending) {
    return <FullPageSpinner label="Loading your dashboard..." />;
  }
  if (!me) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }
  return <Outlet />;
}

/** The mirror image: an already-authenticated visitor has no use for /login. */
export function RedirectIfAuthenticated() {
  const { data: me, isPending } = useMe();

  if (isPending) {
    return <FullPageSpinner label="Loading..." />;
  }
  if (me) {
    return <Navigate to="/" replace />;
  }
  return <Outlet />;
}
