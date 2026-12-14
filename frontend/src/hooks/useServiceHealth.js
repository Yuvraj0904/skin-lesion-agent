import { useCallback, useEffect, useState } from 'react';
import { fetchBackendHealth } from '../features/health/api/healthApi.js';

export function useServiceHealth() {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const payload = await fetchBackendHealth();
      setHealth(payload.data);
    } catch (err) {
      setHealth(null);
      setError(err.message || 'Unable to reach backend health endpoint.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  return { health, loading, error, refresh };
}
