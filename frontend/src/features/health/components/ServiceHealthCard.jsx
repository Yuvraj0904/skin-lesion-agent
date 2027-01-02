import { StatusBadge } from '../../../components/StatusBadge.jsx';
import { formatIsoTimestamp, formatUptime } from '../../../utils/formatters.js';

export function ServiceHealthCard({ health, loading, error, onRefresh }) {
  const badgeStatus = loading
    ? 'loading'
    : error
      ? 'error'
      : health?.status === 'ok'
        ? 'ok'
        : 'degraded';

  const badgeLabel = loading
    ? 'Checking'
    : error
      ? 'Unreachable'
      : health?.status || 'Unknown';

  return <section className="panel stack">
    <div className="spread"><StatusBadge status={badgeStatus} label={badgeLabel}/>
      <button className="btn" disabled={loading} onClick={onRefresh}>{loading ? 'Checking…' : 'Refresh'}</button></div>
    {error && <p role="alert" className="error">Could not reach the service. Try refreshing.</p>}
    {health && <details className="technical"><summary>Developer details</summary>
      <dl className="facts">
        <dt>Environment</dt><dd>{health.environment}</dd>
        <dt>Database</dt><dd>{health.dependencies?.mongodb?.status || 'Unknown'}</dd>
        <dt>Uptime</dt><dd>{formatUptime(health.uptimeSeconds)}</dd>
        <dt>Last checked</dt><dd>{formatIsoTimestamp(health.timestamp)}</dd>
      </dl>
    </details>}
  </section>;
}
