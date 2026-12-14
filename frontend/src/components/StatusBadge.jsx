const STATUS_STYLES = {
  ok: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  degraded: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  error: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  loading: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
};

export function StatusBadge({ status = 'loading', label }) {
  const styleClass = STATUS_STYLES[status] || STATUS_STYLES.loading;
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-wide ${styleClass}`}
    >
      <span className="h-2 w-2 rounded-full bg-current" aria-hidden="true" />
      {label || status}
    </span>
  );
}
