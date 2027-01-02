export function StatusBadge({ status = 'loading', label }) {
  return <span role="status" className={status === 'ok' ? 'notice' : 'warning'}>{label || status}</span>;
}
