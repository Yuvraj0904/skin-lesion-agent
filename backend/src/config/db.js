import mongoose from 'mongoose';
import { redactSensitiveData } from '../utils/logger.js';

const MONGOOSE_STATES = Object.freeze({
  0: 'disconnected',
  1: 'connected',
  2: 'connecting',
  3: 'disconnecting',
});

const DEFAULT_CONNECT_OPTIONS = Object.freeze({
  serverSelectionTimeoutMS: 5000,
  connectTimeoutMS: 10000,
  socketTimeoutMS: 45000,
  maxPoolSize: 20,
});

const DEFAULT_READINESS_TIMEOUT_MS = 2000;
const MAX_READINESS_TIMEOUT_MS = 10000;

const clientStates = new WeakMap();

function getClientState(mongooseClient) {
  let state = clientStates.get(mongooseClient);
  if (!state) {
    state = {
      initialized: false,
      connectPromise: null,
      disconnectPromise: null,
      waitingDisconnect: null,
      lastDisconnectError: null,
      logger: null,
    };
    clientStates.set(mongooseClient, state);
  }
  return state;
}

function logSafeError(logger, message, error) {
  if (!logger || typeof logger.error !== 'function') {
    return;
  }
  logger.error(message, { error: redactSensitiveData(error) });
}

function registerConnectionListeners(mongooseClient, state) {
  if (state.initialized || typeof mongooseClient.connection?.on !== 'function') {
    return;
  }

  const { connection } = mongooseClient;

  connection.on('error', (error) => {
    logSafeError(state.logger, 'MongoDB connection error', error);
  });

  connection.on('disconnected', () => {
    state.logger?.warn('MongoDB disconnected');
  });

  connection.on('reconnected', () => {
    state.logger?.info('MongoDB reconnected', {
      host: connection.host,
      database: connection.name,
    });
  });

  state.initialized = true;
}

export function normalizeReadinessTimeout(timeoutMs) {
  if (typeof timeoutMs !== 'number' && typeof timeoutMs !== 'string') {
    return DEFAULT_READINESS_TIMEOUT_MS;
  }
  if (typeof timeoutMs === 'string' && timeoutMs.trim() === '') {
    return DEFAULT_READINESS_TIMEOUT_MS;
  }

  let numeric;
  try {
    numeric = Number(timeoutMs);
  } catch {
    return DEFAULT_READINESS_TIMEOUT_MS;
  }

  if (!Number.isFinite(numeric) || numeric <= 0) {
    return DEFAULT_READINESS_TIMEOUT_MS;
  }

  return Math.max(1, Math.min(Math.floor(numeric), MAX_READINESS_TIMEOUT_MS));
}

function createUnsafeStateError(readyState, lastDisconnectError) {
  if (lastDisconnectError) {
    return new Error(
      `Cannot connect to MongoDB after a failed disconnection (state: ${MONGOOSE_STATES[readyState] || 'unknown'}).`,
      { cause: lastDisconnectError },
    );
  }

  return new Error(
    `Cannot connect to MongoDB while connection is in "${MONGOOSE_STATES[readyState] || 'unknown'}" state.`,
  );
}

export function buildConnectionOptions({ isProduction = false } = {}) {
  return {
    ...DEFAULT_CONNECT_OPTIONS,
    autoIndex: !isProduction,
  };
}

export function getDatabaseStatus({ mongooseClient = mongoose } = {}) {
  const readyState = mongooseClient.connection?.readyState ?? 0;
  return {
    readyState,
    status: MONGOOSE_STATES[readyState] || 'unknown',
    connected: readyState === 1,
  };
}

export async function checkDatabaseReadiness({
  mongooseClient = mongoose,
  timeoutMs,
} = {}) {
  const status = getDatabaseStatus({ mongooseClient });
  if (!status.connected) {
    return {
      ...status,
      ready: false,
    };
  }

  const dbHandle = mongooseClient.connection?.db;
  const adminFactory = dbHandle?.admin;
  if (!dbHandle || typeof adminFactory !== 'function') {
    return {
      readyState: status.readyState,
      status: 'unavailable',
      connected: false,
      ready: false,
    };
  }

  const boundedTimeoutMs = normalizeReadinessTimeout(timeoutMs);
  let timeoutId;

  const pingPromise = Promise.resolve().then(() =>
    adminFactory.call(dbHandle).ping({ maxTimeMS: boundedTimeoutMs }),
  );
  // Prevent late driver rejections after timeout from causing unhandledRejection
  pingPromise.catch(() => {});

  const timeoutPromise = new Promise((_, reject) => {
    timeoutId = setTimeout(() => {
      reject(new Error('Database readiness ping timed out'));
    }, boundedTimeoutMs);
    timeoutId.unref?.();
  });

  try {
    await Promise.race([pingPromise, timeoutPromise]);

    const currentStatus = getDatabaseStatus({ mongooseClient });
    if (!currentStatus.connected) {
      return {
        ...currentStatus,
        ready: false,
      };
    }

    return {
      ...currentStatus,
      ready: true,
    };
  } catch {
    return {
      readyState: status.readyState,
      status: 'unavailable',
      connected: false,
      ready: false,
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

export function connectDatabase(mongodbUri, logger, options = {}) {
  if (typeof mongodbUri !== 'string' || mongodbUri.trim() === '') {
    return Promise.reject(new Error('A valid MongoDB connection URI is required.'));
  }

  const { mongooseClient = mongoose, isProduction = false } = options;
  const state = getClientState(mongooseClient);
  state.logger = logger ?? state.logger;

  registerConnectionListeners(mongooseClient, state);

  const pendingDisconnect = state.disconnectPromise;

  if (
    state.connectPromise &&
    (!pendingDisconnect || state.waitingDisconnect === pendingDisconnect)
  ) {
    return state.connectPromise;
  }

  if (!pendingDisconnect) {
    const readyState = mongooseClient.connection?.readyState ?? 0;

    if (state.lastDisconnectError) {
      const unsafeError = createUnsafeStateError(readyState, state.lastDisconnectError);
      logSafeError(state.logger, 'MongoDB connection blocked due to prior disconnection failure', unsafeError);
      return Promise.reject(unsafeError);
    }

    if (readyState === 1) {
      state.logger?.debug?.('MongoDB already connected; reusing existing connection');
      return Promise.resolve(mongooseClient.connection);
    }

    if (readyState !== 0) {
      const unsafeError = createUnsafeStateError(readyState);
      logSafeError(state.logger, 'MongoDB connection blocked due to unsafe connection state', unsafeError);
      return Promise.reject(unsafeError);
    }
  }

  const connectOptions = buildConnectionOptions({ isProduction });

  const promise = (async () => {
    if (pendingDisconnect) {
      try {
        await pendingDisconnect;
      } catch (disconnectError) {
        logSafeError(
          state.logger,
          'MongoDB connection aborted because pending disconnection failed',
          disconnectError,
        );
        throw disconnectError;
      }
    }

    const readyState = mongooseClient.connection?.readyState ?? 0;
    if (state.lastDisconnectError || readyState !== 0) {
      if (!state.lastDisconnectError && readyState === 1) {
        state.logger?.debug?.('MongoDB already connected; reusing existing connection');
        return mongooseClient.connection;
      }

      const unsafeError = createUnsafeStateError(readyState, state.lastDisconnectError);
      logSafeError(state.logger, 'MongoDB connection blocked due to unsafe connection state', unsafeError);
      throw unsafeError;
    }

    try {
      if (typeof mongooseClient.set === 'function') {
        mongooseClient.set('strictQuery', true);
      }

      await mongooseClient.connect(mongodbUri, connectOptions);
      state.logger?.info('MongoDB connected successfully', {
        host: mongooseClient.connection?.host,
        database: mongooseClient.connection?.name,
      });
      return mongooseClient.connection;
    } catch (error) {
      logSafeError(state.logger, 'MongoDB initial connection failed', error);
      throw error;
    }
  })();

  const trackedPromise = promise.finally(() => {
    if (state.connectPromise === trackedPromise) {
      state.connectPromise = null;
      state.waitingDisconnect = null;
    }
  });

  state.connectPromise = trackedPromise;
  state.waitingDisconnect = pendingDisconnect;
  return trackedPromise;
}

export function disconnectDatabase(logger, { mongooseClient = mongoose } = {}) {
  const state = getClientState(mongooseClient);
  if (logger) {
    state.logger = logger;
  }

  if (state.disconnectPromise) {
    return state.disconnectPromise;
  }

  const pendingConnect = state.connectPromise;

  const promise = (async () => {
    if (pendingConnect) {
      await pendingConnect.catch(() => {});
    }

    const readyState = mongooseClient.connection?.readyState ?? 0;
    if (readyState !== 0) {
      try {
        await mongooseClient.disconnect();
        state.lastDisconnectError = null;
        state.logger?.info('MongoDB connection closed');
      } catch (error) {
        state.lastDisconnectError = error;
        logSafeError(state.logger, 'MongoDB disconnection failed', error);
        throw error;
      }
    } else {
      state.lastDisconnectError = null;
    }
  })();

  const trackedPromise = promise.finally(() => {
    if (state.disconnectPromise === trackedPromise) {
      state.disconnectPromise = null;
    }
  });

  state.disconnectPromise = trackedPromise;
  return trackedPromise;
}
