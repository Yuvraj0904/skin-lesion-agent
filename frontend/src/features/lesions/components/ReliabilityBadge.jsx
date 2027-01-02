export function ReliabilityBadge({ reliability }) {
  return <span className="caption">Comparison quality · {reliability || 'unavailable'}</span>;
}

export function QualityBadge({ status }) {
  return <span className={status === 'poor' ? 'warning' : 'caption'}>
    Photo quality · {status || 'unavailable'}
  </span>;
}
