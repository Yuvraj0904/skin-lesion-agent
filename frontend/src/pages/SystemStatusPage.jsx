import { ServiceHealthCard } from '../features/health/components/ServiceHealthCard.jsx';
import { useServiceHealth } from '../hooks/useServiceHealth.js';

export function SystemStatusPage() {
  const { health, loading, error, refresh } = useServiceHealth();

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white">System Health &amp; Diagnostics</h1>
        <p className="mt-1 text-sm text-slate-400">
          Real-time verification of frontend-to-backend connectivity and dependency state.
        </p>
      </div>

      <ServiceHealthCard health={health} loading={loading} error={error} onRefresh={refresh} />
    </div>
  );
}
