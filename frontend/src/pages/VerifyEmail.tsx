import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { Alert } from '@/components/ui/alert';
import { buttonVariants } from '@/components/ui/button-variants';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { ME_QUERY_KEY } from '@/hooks/useAuth';
import { ApiError, api } from '@/lib/api';

export function VerifyEmailPage() {
  const [searchParams] = useSearchParams();
  const token = searchParams.get('token');
  const queryClient = useQueryClient();
  const attempted = useRef(false);

  const verify = useMutation({
    mutationFn: (value: string) => api.verifyEmail(value),
    onSuccess: () => {
      // /me now reports email_verified: true, which clears the banner.
      void queryClient.invalidateQueries({ queryKey: ME_QUERY_KEY });
    },
  });

  const { mutate } = verify;
  useEffect(() => {
    // Verification tokens are single use, so fire exactly once even under
    // React's development double-render.
    if (token && !attempted.current) {
      attempted.current = true;
      mutate(token);
    }
  }, [token, mutate]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4 py-12">
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Email verification</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {!token && <Alert variant="destructive">This link is missing its token.</Alert>}
          {token && verify.isPending && (
            <p className="text-sm text-muted-foreground">Verifying your email...</p>
          )}
          {verify.isSuccess && (
            <Alert variant="success">Your email is verified. Thanks!</Alert>
          )}
          {verify.isError && (
            <Alert variant="destructive">
              {verify.error instanceof ApiError
                ? verify.error.message
                : 'Could not verify this link.'}
            </Alert>
          )}
          <Link to="/" className={buttonVariants({ variant: 'outline', className: 'w-full' })}>
            Go to dashboard
          </Link>
        </CardContent>
      </Card>
    </div>
  );
}
