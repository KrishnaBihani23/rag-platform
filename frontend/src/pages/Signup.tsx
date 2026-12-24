import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';

import { Alert } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { ME_QUERY_KEY } from '@/hooks/useAuth';
import { ApiError, api } from '@/lib/api';

const MIN_PASSWORD_LENGTH = 10;

interface FieldErrors {
  full_name?: string;
  email?: string;
  password?: string;
  institute_name?: string;
}

function validate(values: {
  full_name: string;
  email: string;
  password: string;
  institute_name: string;
}): FieldErrors {
  const errors: FieldErrors = {};
  if (!values.full_name.trim()) errors.full_name = 'Please enter your name.';
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(values.email)) errors.email = 'Enter a valid email address.';
  if (values.password.length < MIN_PASSWORD_LENGTH) {
    errors.password = `Use at least ${MIN_PASSWORD_LENGTH} characters.`;
  }
  if (!values.institute_name.trim()) errors.institute_name = 'Please enter your institute name.';
  return errors;
}

export function SignupPage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [values, setValues] = useState({
    full_name: '',
    email: '',
    password: '',
    institute_name: '',
  });
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});

  const signup = useMutation({
    mutationFn: () => api.signup(values),
    onSuccess: (me) => {
      queryClient.setQueryData(ME_QUERY_KEY, me);
      navigate('/', { replace: true });
    },
  });

  const serverError =
    signup.error instanceof ApiError
      ? signup.error.message
      : signup.error
        ? 'Could not reach the server. Please try again.'
        : null;

  const update = (field: keyof typeof values) => (event: React.ChangeEvent<HTMLInputElement>) =>
    setValues((current) => ({ ...current, [field]: event.target.value }));

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4 py-12">
      <Card className="w-full max-w-md">
        <CardHeader>
          <CardTitle>Create your account</CardTitle>
          <CardDescription>Set up your institute's assistant in a few minutes.</CardDescription>
        </CardHeader>
        <CardContent>
          <form
            className="space-y-4"
            noValidate
            onSubmit={(event) => {
              event.preventDefault();
              const errors = validate(values);
              setFieldErrors(errors);
              if (Object.keys(errors).length === 0) {
                signup.mutate();
              }
            }}
          >
            {serverError && <Alert variant="destructive">{serverError}</Alert>}

            <div className="space-y-2">
              <Label htmlFor="full_name">Full name</Label>
              <Input id="full_name" value={values.full_name} onChange={update('full_name')} />
              {fieldErrors.full_name && (
                <p className="text-xs text-destructive">{fieldErrors.full_name}</p>
              )}
            </div>

            <div className="space-y-2">
              <Label htmlFor="institute_name">Institute name</Label>
              <Input
                id="institute_name"
                value={values.institute_name}
                onChange={update('institute_name')}
              />
              {fieldErrors.institute_name && (
                <p className="text-xs text-destructive">{fieldErrors.institute_name}</p>
              )}
            </div>

            <div className="space-y-2">
              <Label htmlFor="email">Email</Label>
              <Input
                id="email"
                type="email"
                autoComplete="email"
                value={values.email}
                onChange={update('email')}
              />
              {fieldErrors.email && <p className="text-xs text-destructive">{fieldErrors.email}</p>}
            </div>

            <div className="space-y-2">
              <Label htmlFor="password">Password</Label>
              <Input
                id="password"
                type="password"
                autoComplete="new-password"
                value={values.password}
                onChange={update('password')}
              />
              {fieldErrors.password ? (
                <p className="text-xs text-destructive">{fieldErrors.password}</p>
              ) : (
                <p className="text-xs text-muted-foreground">
                  At least {MIN_PASSWORD_LENGTH} characters.
                </p>
              )}
            </div>

            <Button type="submit" className="w-full" disabled={signup.isPending}>
              {signup.isPending ? 'Creating account...' : 'Create account'}
            </Button>
          </form>

          <p className="mt-6 text-center text-sm text-muted-foreground">
            Already have an account?{' '}
            <Link to="/login" className="font-medium text-primary hover:underline">
              Sign in
            </Link>
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
