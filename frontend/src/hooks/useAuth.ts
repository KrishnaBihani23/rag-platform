import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';

import { ApiError, api, type Me } from '@/lib/api';

export const ME_QUERY_KEY = ['auth', 'me'] as const;

/**
 * The single source of truth for "who is logged in".
 *
 * A 401 here is a normal answer ("nobody"), not an error to retry, so retry is
 * off and the 401 is turned into `null` rather than thrown - the route guard
 * reads it to decide where to send the browser.
 */
export function useMe() {
  return useQuery<Me | null>({
    queryKey: ME_QUERY_KEY,
    queryFn: async () => {
      try {
        return await api.me();
      } catch (error) {
        if (error instanceof ApiError && error.status === 401) {
          return null;
        }
        throw error;
      }
    },
    retry: false,
    staleTime: 30_000,
  });
}

export function useLogout() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: () => api.logout(),
    onSuccess: () => {
      queryClient.setQueryData(ME_QUERY_KEY, null);
      queryClient.clear();
    },
  });
}

export function useSwitchTenant() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (tenantId: string) => api.switchTenant(tenantId),
    onSuccess: (me) => {
      queryClient.setQueryData(ME_QUERY_KEY, me);
      // Tenant-scoped data is now wrong for the new tenant.
      void queryClient.invalidateQueries({ queryKey: ['tenant'] });
      void queryClient.invalidateQueries({ queryKey: ['bots'] });
      void queryClient.invalidateQueries({ queryKey: ['knowledge-bases'] });
    },
  });
}

export function useResendVerification() {
  return useMutation({ mutationFn: () => api.resendVerification() });
}
