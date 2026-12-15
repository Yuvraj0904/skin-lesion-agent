import { checkDatabaseReadiness } from '../config/db.js';

const UNAVAILABLE_DB_STATUS = Object.freeze({
  readyState: 0,
  status: 'unavailable',
  connected: false,
  ready: false,
});

async function resolveDatabaseReadiness(checkDbReadiness) {
  try {
    const db = await checkDbReadiness();
    if (!db || typeof db !== 'object' || Array.isArray(db)) {
      return UNAVAILABLE_DB_STATUS;
    }

    if (
      typeof db.status !== 'string' ||
      db.status.trim() === '' ||
      typeof db.connected !== 'boolean' ||
      typeof db.ready !== 'boolean'
    ) {
      return UNAVAILABLE_DB_STATUS;
    }

    if (db.ready === true && db.connected !== true) {
      return UNAVAILABLE_DB_STATUS;
    }

    const connected = db.connected === true;
    const ready = db.ready === true && connected;

    return {
      status: db.status,
      connected,
      ready,
    };
  } catch {
    return UNAVAILABLE_DB_STATUS;
  }
}

export function getLivenessStatus(env) {
  return {
    status: 'ok',
    service: 'backend',
    environment: env.nodeEnv,
    uptimeSeconds: Number(process.uptime().toFixed(2)),
    timestamp: new Date().toISOString(),
  };
}

export async function getReadinessStatus(env, { checkDbReadiness = checkDatabaseReadiness } = {}) {
  const db = await resolveDatabaseReadiness(checkDbReadiness);

  return {
    status: db.ready ? 'ready' : 'unavailable',
    ready: db.ready,
    service: 'backend',
    environment: env.nodeEnv,
    timestamp: new Date().toISOString(),
    dependencies: {
      mongodb: {
        status: db.status,
        connected: db.connected,
      },
    },
  };
}

export async function getHealthStatus(env, { checkDbReadiness = checkDatabaseReadiness } = {}) {
  const db = await resolveDatabaseReadiness(checkDbReadiness);

  return {
    status: db.ready ? 'ok' : 'degraded',
    service: 'backend',
    environment: env.nodeEnv,
    uptimeSeconds: Number(process.uptime().toFixed(2)),
    timestamp: new Date().toISOString(),
    checks: {
      liveness: 'ok',
      readiness: db.ready ? 'ready' : 'unavailable',
    },
    dependencies: {
      mongodb: {
        status: db.status,
        connected: db.connected,
      },
    },
  };
}
