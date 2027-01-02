import { ServiceHealthCard } from '../features/health/components/ServiceHealthCard.jsx';
import { useServiceHealth } from '../hooks/useServiceHealth.js';

export function SystemStatusPage() {
  const { health, loading, error, refresh } = useServiceHealth();

  return (
    <div className="stack">
      <div>
        <h1 >System status</h1>
        <p >
          Check whether the service is available. Developer details appear below.
        </p>
      </div>

      <ServiceHealthCard health={health} loading={loading} error={error} onRefresh={refresh} />
    </div>
  );
}
