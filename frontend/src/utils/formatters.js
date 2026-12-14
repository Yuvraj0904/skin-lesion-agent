export function formatUptime(seconds) {
  if (typeof seconds !== 'number' || Number.isNaN(seconds)) {
    return 'N/A';
  }
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = Math.floor(seconds % 60);
  return `${minutes}m ${remainingSeconds}s`;
}

export function formatIsoTimestamp(isoString) {
  if (!isoString) {
    return 'N/A';
  }
  const date = new Date(isoString);
  return Number.isNaN(date.getTime()) ? 'Invalid date' : date.toLocaleString();
}
