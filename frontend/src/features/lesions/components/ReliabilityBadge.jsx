const RELIABILITY_STYLES = Object.freeze({
  reliable: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  limited: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  unreliable: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
});

const QUALITY_STYLES = Object.freeze({
  acceptable: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  fair: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  poor: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  unavailable: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
});

export function ReliabilityBadge({ reliability }) {
  const key = String(reliability || 'unreliable').toLowerCase();
  const styleClass = RELIABILITY_STYLES[key] || RELIABILITY_STYLES.unreliable;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ${styleClass}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      {key}
    </span>
  );
}

export function QualityBadge({ status }) {
  const key = String(status || 'unavailable').toLowerCase();
  const styleClass = QUALITY_STYLES[key] || QUALITY_STYLES.unavailable;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium capitalize ${styleClass}`}
    >
      Quality: {key}
    </span>
  );
}
