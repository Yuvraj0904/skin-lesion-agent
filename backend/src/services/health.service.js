import { getDatabaseStatus } from '../config/db.js';

export function getHealthStatus(env) {
  const db = getDatabaseStatus();

  return {
    status: db.connected ? 'ok' : 'degraded',
    service: 'backend',
    environment: env.nodeEnv,
    uptimeSeconds: Number(process.uptime().toFixed(2)),
    timestamp: new Date().toISOString(),
    dependencies: {
      mongodb: {
        status: db.status,
        connected: db.connected,
      },
    },
  };
}
