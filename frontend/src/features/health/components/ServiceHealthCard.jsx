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

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-xl">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-white">Application Backend Health</h2>
          <p className="text-sm text-slate-400">
            Live connectivity check against Express API (<code className="text-cyan-300">GET /api/health</code>)
          </p>
        </div>
        <div className="flex items-center gap-3">
          <StatusBadge status={badgeStatus} label={badgeLabel} />
          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
          >
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>
      </div>

      {error ? (
        <div className="mt-5 rounded-xl border border-rose-500/30 bg-rose-950/30 p-4 text-sm text-rose-200">
          <p className="font-semibold">Backend connection check failed</p>
          <p className="mt-1 text-rose-300">{error}</p>
        </div>
      ) : null}

      {health ? (
        <dl className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Environment</dt>
            <dd className="mt-1 text-sm font-semibold text-white">{health.environment}</dd>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">MongoDB Dependency</dt>
            <dd className="mt-1 text-sm font-semibold text-white">
              {health.dependencies?.mongodb?.status || 'unknown'}
            </dd>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Uptime</dt>
            <dd className="mt-1 text-sm font-semibold text-white">{formatUptime(health.uptimeSeconds)}</dd>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Last Checked</dt>
            <dd className="mt-1 text-sm font-semibold text-white">{formatIsoTimestamp(health.timestamp)}</dd>
          </div>
        </dl>
      ) : null}
    </section>
  );
}
