import { useQuery } from '@tanstack/react-query';

import { StatusBadge } from '@/components/ui/badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { api } from '@/lib/api';

function StatCard({ label, value }: { label: string; value: string | number }) {
  return (
    <Card>
      <CardContent className="p-6">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className="mt-1 text-3xl font-semibold tabular-nums">{value}</p>
      </CardContent>
    </Card>
  );
}

export function OverviewPage() {
  const tenant = useQuery({ queryKey: ['tenant'], queryFn: api.tenant });
  const knowledgeBases = useQuery({ queryKey: ['knowledge-bases'], queryFn: api.knowledgeBases });
  const bots = useQuery({ queryKey: ['bots'], queryFn: api.bots });

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">
          {tenant.data?.name ?? 'Overview'}
        </h1>
        <p className="text-sm text-muted-foreground">
          {tenant.isPending ? 'Loading your institute...' : "Here's where your assistant stands."}
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <StatCard
          label="Knowledge bases"
          value={knowledgeBases.isPending ? '-' : (knowledgeBases.data?.length ?? 0)}
        />
        <StatCard label="Chatbots" value={bots.isPending ? '-' : (bots.data?.length ?? 0)} />
        <StatCard label="Plan" value="Pilot" />
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Chatbots</CardTitle>
          <CardDescription>Every assistant configured for this institute.</CardDescription>
        </CardHeader>
        <CardContent>
          {bots.isPending && <p className="text-sm text-muted-foreground">Loading chatbots...</p>}
          {bots.isError && (
            <p className="text-sm text-destructive">Could not load chatbots right now.</p>
          )}
          {bots.data?.length === 0 && (
            <p className="text-sm text-muted-foreground">No chatbots yet.</p>
          )}
          {bots.data && bots.data.length > 0 && (
            <ul className="divide-y divide-border">
              {bots.data.map((bot) => (
                <li key={bot.id} className="flex items-center justify-between gap-4 py-3">
                  <span className="min-w-0 truncate text-sm font-medium">{bot.name}</span>
                  <StatusBadge status={bot.status} />
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
