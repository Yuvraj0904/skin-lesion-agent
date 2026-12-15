import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { describe, it } from 'node:test';
import { bootstrap, createShutdownHandler, startServer } from '../server.js';
import {
  checkDatabaseReadiness,
  connectDatabase,
  disconnectDatabase,
  getDatabaseStatus,
  normalizeReadinessTimeout,
} from '../src/config/db.js';
import { loadEnv } from '../src/config/env.js';
import { createLogger } from '../src/utils/logger.js';

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function flushTurn() {
  return new Promise((resolve) => setImmediate(resolve));
}

function createSpyLogger() {
  const entries = [];
  return {
    entries,
    debug(message, meta) {
      entries.push({ level: 'debug', message, meta });
    },
    info(message, meta) {
      entries.push({ level: 'info', message, meta });
    },
    warn(message, meta) {
      entries.push({ level: 'warn', message, meta });
    },
    error(message, meta) {
      entries.push({ level: 'error', message, meta });
    },
  };
}

function captureRealLoggerOutput(runFn) {
  const lines = [];
  const origLog = console.log;
  const origWarn = console.warn;
  const origError = console.error;
  console.log = (line) => lines.push({ stream: 'log', line });
  console.warn = (line) => lines.push({ stream: 'warn', line });
  console.error = (line) => lines.push({ stream: 'error', line });

  const logger = createLogger({ service: 'backend-test', level: 'debug' });
  return Promise.resolve()
    .then(() => runFn(logger, lines))
    .finally(() => {
      console.log = origLog;
      console.warn = origWarn;
      console.error = origError;
    });
}

function assertNoCredentialLeak(entry, secretPassword, fullUri) {
  assert.ok(entry.meta?.error, 'Expected sanitized error metadata to be logged');
  assert.equal(entry.meta.error.stack, undefined, 'Error stack must never be logged');
  assert.equal(
    String(entry.meta.error.message || '').includes(secretPassword),
    false,
    'Sanitized error.message must not contain raw password',
  );
  assert.equal(
    String(entry.meta.error.message || '').includes(fullUri),
    false,
    'Sanitized error.message must not contain full URI',
  );
  const serialized = JSON.stringify(entry);
  assert.equal(serialized.includes(secretPassword), false);
  assert.equal(serialized.includes(fullUri), false);
}

function createMockMongooseClient({
  initialReadyState = 0,
  connectImpl,
  disconnectImpl,
  pingImpl,
  omitDb = false,
  omitAdmin = false,
} = {}) {
  const connection = new EventEmitter();
  connection.readyState = initialReadyState;
  connection.host = 'mongodb';
  connection.name = 'skin_lesion_agent';

  if (!omitDb && pingImpl) {
    connection.db = omitAdmin
      ? {}
      : {
          admin() {
            return {
              ping: pingImpl,
            };
          },
        };
  } else if (!omitDb && omitAdmin) {
    connection.db = {};
  }

  const calls = {
    set: [],
    connect: [],
    disconnect: 0,
  };

  const client = {
    connection,
    calls,
    set(key, value) {
      calls.set.push([key, value]);
    },
    async connect(uri, options) {
      calls.connect.push({ uri, options });
      if (connectImpl) {
        await connectImpl(connection, uri, options);
      } else {
        connection.readyState = 1;
      }
      return client;
    },
    async disconnect() {
      calls.disconnect += 1;
      if (disconnectImpl) {
        await disconnectImpl(connection);
      } else {
        connection.readyState = 0;
      }
    },
  };

  return client;
}

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5055',
    MONGODB_URI: 'mongodb://dev_user:SecretDbPass123@mongodb:27017/skin_lesion_agent?authSource=admin',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'info',
    ...overrides,
  });
}

describe('MongoDB Connection Module', () => {
  it('connects successfully with production-safe options and does not log credentials', async () => {
    const logger = createSpyLogger();
    const client = createMockMongooseClient();
    const secretUri = 'mongodb://admin:TopSecretPass99@mongodb:27017/skin_lesion_agent?authSource=admin';

    await connectDatabase(secretUri, logger, { mongooseClient: client, isProduction: true });

    assert.deepEqual(client.calls.set, [['strictQuery', true]]);
    assert.equal(client.calls.connect.length, 1);
    assert.equal(client.calls.connect[0].options.serverSelectionTimeoutMS, 5000);
    assert.equal(client.calls.connect[0].options.connectTimeoutMS, 10000);
    assert.equal(client.calls.connect[0].options.socketTimeoutMS, 45000);
    assert.equal(client.calls.connect[0].options.maxPoolSize, 20);
    assert.equal(client.calls.connect[0].options.autoIndex, false);

    const status = getDatabaseStatus({ mongooseClient: client });
    assert.deepEqual(status, { readyState: 1, status: 'connected', connected: true });

    const serializedLogs = JSON.stringify(logger.entries);
    assert.equal(serializedLogs.includes('TopSecretPass99'), false);
    assert.equal(serializedLogs.includes(secretUri), false);
    assert.ok(logger.entries.some((entry) => entry.level === 'info' && entry.message.includes('connected')));
  });

  it('prevents duplicate connections when already connected or connecting concurrently', async () => {
    const logger = createSpyLogger();
    const connectDeferred = createDeferred();
    const client = createMockMongooseClient({
      connectImpl: (connection) => {
        connection.readyState = 2;
        return connectDeferred.promise.then(() => {
          connection.readyState = 1;
        });
      },
    });

    const p1 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    const p2 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });

    assert.equal(p1, p2);
    connectDeferred.resolve();
    await Promise.all([p1, p2]);

    assert.equal(client.calls.connect.length, 1);

    await connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    assert.equal(client.calls.connect.length, 1);
  });

  it('redacts credentials from Error.message, omits Error.stack, and sanitizes driver error logs', async () => {
    const secretPassword = 'SuperSecretMongoPass99';
    const secretUri = `mongodb+srv://prod_user:${secretPassword}@cluster0.mongodb.net/skin_lesion_agent`;

    const spyLogger = createSpyLogger();
    const failingConnectClient = createMockMongooseClient({
      connectImpl: async () => {
        const driverError = new Error(`Authentication failed for ${secretUri}`);
        driverError.name = 'MongoServerError';
        driverError.code = 18;
        driverError.stack = `MongoServerError: ${secretUri}\n    at Connection.openUri (db.js:1)`;
        driverError.cause = new Error(`Nested cause ${secretUri}`);
        throw driverError;
      },
    });

    await assert.rejects(
      () => connectDatabase(secretUri, spyLogger, { mongooseClient: failingConnectClient }),
      /Authentication failed/,
    );

    const connectErrorLog = spyLogger.entries.find((e) => e.message === 'MongoDB initial connection failed');
    assert.ok(connectErrorLog);
    assert.equal(connectErrorLog.meta.error.name, 'MongoServerError');
    assert.equal(connectErrorLog.meta.error.code, 18);
    assertNoCredentialLeak(connectErrorLog, secretPassword, secretUri);

    // Verify listener and disconnection errors also sanitize Error.message and drop stack
    const failingDisconnectClient = createMockMongooseClient({
      initialReadyState: 1,
      disconnectImpl: async () => {
        const closeError = new Error(`Socket close failed for ${secretUri}`);
        closeError.name = 'MongoNetworkError';
        closeError.code = 'ECONNRESET';
        closeError.stack = `MongoNetworkError: ${secretUri}\n    at Pool.close (pool.js:42)`;
        throw closeError;
      },
    });

    await connectDatabase(secretUri, spyLogger, { mongooseClient: failingDisconnectClient });
    const listenerError = new Error(`Pool error on ${secretUri}`);
    listenerError.code = 'ETIMEDOUT';
    listenerError.stack = `Error: ${secretUri}\n    at Socket.onError`;
    failingDisconnectClient.connection.emit('error', listenerError);

    const listenerLog = spyLogger.entries.find((e) => e.message === 'MongoDB connection error');
    assert.ok(listenerLog);
    assert.equal(listenerLog.meta.error.code, 'ETIMEDOUT');
    assertNoCredentialLeak(listenerLog, secretPassword, secretUri);

    await assert.rejects(
      () => disconnectDatabase(spyLogger, { mongooseClient: failingDisconnectClient }),
      /Socket close failed/,
    );
    const disconnectLog = spyLogger.entries.find((e) => e.message === 'MongoDB disconnection failed');
    assert.ok(disconnectLog);
    assert.equal(disconnectLog.meta.error.name, 'MongoNetworkError');
    assertNoCredentialLeak(disconnectLog, secretPassword, secretUri);

    // Also verify end-to-end serialized JSON output from the real createLogger()
    await captureRealLoggerOutput(async (realLogger, lines) => {
      await assert.rejects(
        () => connectDatabase(secretUri, realLogger, { mongooseClient: failingConnectClient }),
        /Authentication failed/,
      );
      assert.equal(lines.length, 1);
      assert.equal(lines[0].stream, 'error');
      const parsed = JSON.parse(lines[0].line);
      assert.equal(parsed.message, 'MongoDB initial connection failed');
      assert.equal(parsed.meta.error.name, 'MongoServerError');
      assert.equal(parsed.meta.error.code, 18);
      assert.equal(parsed.meta.error.stack, undefined);
      assert.equal(lines[0].line.includes(secretPassword), false);
      assert.equal(lines[0].line.includes(secretUri), false);
    });
  });

  it('logs connection error, unexpected disconnection, and reconnection events once per client', async () => {
    const logger = createSpyLogger();
    const client = createMockMongooseClient();

    await connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    await connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });

    client.connection.emit('error', new Error('Transient socket error'));
    client.connection.emit('disconnected');
    client.connection.emit('reconnected');

    assert.equal(logger.entries.filter((e) => e.message === 'MongoDB connection error').length, 1);
    assert.equal(logger.entries.filter((e) => e.message === 'MongoDB disconnected').length, 1);
    assert.equal(logger.entries.filter((e) => e.message === 'MongoDB reconnected').length, 1);
  });

  it('disconnects active connections and skips when already disconnected', async () => {
    const logger = createSpyLogger();
    const client = createMockMongooseClient({ initialReadyState: 1 });

    await disconnectDatabase(logger, { mongooseClient: client });
    assert.equal(client.calls.disconnect, 1);
    assert.equal(getDatabaseStatus({ mongooseClient: client }).connected, false);

    await disconnectDatabase(logger, { mongooseClient: client });
    assert.equal(client.calls.disconnect, 1);
  });

  it('normalizes readiness timeouts robustly including Symbols and throwing objects', async () => {
    const throwingPrimitiveObj = {
      [Symbol.toPrimitive]() {
        throw new Error('Cannot coerce');
      },
    };
    const throwingValueOfObj = {
      valueOf() {
        throw new Error('Cannot valueOf');
      },
    };
    const nullProtoObj = Object.create(null);

    assert.equal(normalizeReadinessTimeout(undefined), 2000);
    assert.equal(normalizeReadinessTimeout(null), 2000);
    assert.equal(normalizeReadinessTimeout(''), 2000);
    assert.equal(normalizeReadinessTimeout('   '), 2000);
    assert.equal(normalizeReadinessTimeout(true), 2000);
    assert.equal(normalizeReadinessTimeout(false), 2000);
    assert.equal(normalizeReadinessTimeout(Symbol('timeout')), 2000);
    assert.equal(normalizeReadinessTimeout(throwingPrimitiveObj), 2000);
    assert.equal(normalizeReadinessTimeout(throwingValueOfObj), 2000);
    assert.equal(normalizeReadinessTimeout(nullProtoObj), 2000);
    assert.equal(normalizeReadinessTimeout([100]), 2000);
    assert.equal(normalizeReadinessTimeout(0), 2000);
    assert.equal(normalizeReadinessTimeout(-100), 2000);
    assert.equal(normalizeReadinessTimeout(Number.NaN), 2000);
    assert.equal(normalizeReadinessTimeout(Number.POSITIVE_INFINITY), 2000);
    assert.equal(normalizeReadinessTimeout('not-a-number'), 2000);

    assert.equal(normalizeReadinessTimeout(0.5), 1);
    assert.equal(normalizeReadinessTimeout(0.01), 1);
    assert.equal(normalizeReadinessTimeout(1), 1);
    assert.equal(normalizeReadinessTimeout(150), 150);
    assert.equal(normalizeReadinessTimeout('150'), 150);
    assert.equal(normalizeReadinessTimeout(150.9), 150);
    assert.equal(normalizeReadinessTimeout(10000), 10000);
    assert.equal(normalizeReadinessTimeout(25000), 10000);

    const observedTimeouts = [];
    const client = createMockMongooseClient({
      initialReadyState: 1,
      pingImpl: async (opts) => {
        observedTimeouts.push(opts?.maxTimeMS);
        return { ok: 1 };
      },
    });

    await checkDatabaseReadiness({ mongooseClient: client, timeoutMs: 0.5 });
    await checkDatabaseReadiness({ mongooseClient: client, timeoutMs: 250 });
    await checkDatabaseReadiness({ mongooseClient: client, timeoutMs: Symbol('bad') });
    await checkDatabaseReadiness({ mongooseClient: client, timeoutMs: 50000 });

    assert.deepEqual(observedTimeouts, [1, 250, 2000, 10000]);
  });

  it('fails closed in checkDatabaseReadiness when db/admin is missing, ping fails, or state drops during ping', async () => {
    const missingDbClient = createMockMongooseClient({ initialReadyState: 1, omitDb: true });
    assert.deepEqual(await checkDatabaseReadiness({ mongooseClient: missingDbClient }), {
      readyState: 1,
      status: 'unavailable',
      connected: false,
      ready: false,
    });

    const missingAdminClient = createMockMongooseClient({ initialReadyState: 1, omitAdmin: true });
    assert.deepEqual(await checkDatabaseReadiness({ mongooseClient: missingAdminClient }), {
      readyState: 1,
      status: 'unavailable',
      connected: false,
      ready: false,
    });

    // If connection state drops during an in-flight ping, readiness must recheck and fail closed
    const droppingClient = createMockMongooseClient({
      initialReadyState: 1,
      pingImpl: async () => {
        droppingClient.connection.readyState = 0;
        return { ok: 1 };
      },
    });
    assert.deepEqual(await checkDatabaseReadiness({ mongooseClient: droppingClient }), {
      readyState: 0,
      status: 'disconnected',
      connected: false,
      ready: false,
    });

    const failingPingClient = createMockMongooseClient({
      initialReadyState: 1,
      pingImpl: async () => {
        throw new Error('Ping failed');
      },
    });
    assert.deepEqual(await checkDatabaseReadiness({ mongooseClient: failingPingClient }), {
      readyState: 1,
      status: 'unavailable',
      connected: false,
      ready: false,
    });
  });

  it('handles readiness ping timeout deterministically without late-rejection unhandledRejection', async () => {
    let unhandledTriggered = false;
    const onUnhandled = () => {
      unhandledTriggered = true;
    };
    process.on('unhandledRejection', onUnhandled);

    try {
      const pingStarted = createDeferred();
      const pingControl = createDeferred();

      const slowRejectingPingClient = createMockMongooseClient({
        initialReadyState: 1,
        pingImpl: () => {
          pingStarted.resolve();
          return pingControl.promise;
        },
      });

      const readinessPromise = checkDatabaseReadiness({
        mongooseClient: slowRejectingPingClient,
        timeoutMs: 0.5,
      });

      await pingStarted.promise;
      const timedOutResult = await readinessPromise;

      assert.deepEqual(timedOutResult, {
        readyState: 1,
        status: 'unavailable',
        connected: false,
        ready: false,
      });

      // Explicitly reject the ping only after readiness has already timed out
      pingControl.reject(new Error('Late driver failure'));
      await flushTurn();
      assert.equal(unhandledTriggered, false);
    } finally {
      process.removeListener('unhandledRejection', onUnhandled);
    }
  });

  it('coordinates connectDatabase and disconnectDatabase deterministically without racing or stale promises', async () => {
    const logger = createSpyLogger();
    const order = [];
    const disconnectStarted = createDeferred();
    const disconnectControl = createDeferred();

    const client = createMockMongooseClient({
      initialReadyState: 1,
      disconnectImpl: async (connection) => {
        order.push('disconnect:start');
        connection.readyState = 3;
        disconnectStarted.resolve();
        await disconnectControl.promise;
        connection.readyState = 0;
        order.push('disconnect:end');
      },
      connectImpl: async (connection) => {
        order.push('connect:run');
        connection.readyState = 1;
      },
    });

    const d1 = disconnectDatabase(logger, { mongooseClient: client });
    const d2 = disconnectDatabase(logger, { mongooseClient: client });
    assert.equal(d1, d2);

    const c1 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    const c2 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    assert.equal(c1, c2);

    await disconnectStarted.promise;
    await flushTurn();
    assert.deepEqual(order, ['disconnect:start']);

    disconnectControl.resolve();
    await Promise.all([d1, c1]);

    assert.deepEqual(order, ['disconnect:start', 'disconnect:end', 'connect:run']);
    assert.equal(client.calls.disconnect, 1);
    assert.equal(client.calls.connect.length, 1);
  });

  it('does not join an older connectPromise once a disconnect is queued and clears failed promises', async () => {
    const logger = createSpyLogger();
    const order = [];
    const firstConnectStarted = createDeferred();
    const firstConnectControl = createDeferred();

    const client = createMockMongooseClient({
      initialReadyState: 0,
      connectImpl: async (connection) => {
        const attempt = client.calls.connect.length;
        if (attempt === 1) {
          order.push('connect1:start');
          connection.readyState = 2;
          firstConnectStarted.resolve();
          await firstConnectControl.promise;
          connection.readyState = 1;
          order.push('connect1:end');
          return;
        }
        if (attempt === 2) {
          order.push('connect2:fail');
          connection.readyState = 0;
          throw new Error('Transient failure');
        }
        order.push('connect3:ok');
        connection.readyState = 1;
      },
      disconnectImpl: async (connection) => {
        order.push('disconnect:run');
        connection.readyState = 0;
      },
    });

    const c1 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    await firstConnectStarted.promise;

    const d1 = disconnectDatabase(logger, { mongooseClient: client });
    const c2 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });

    assert.notEqual(c2, c1);
    await flushTurn();
    assert.deepEqual(order, ['connect1:start']);

    firstConnectControl.resolve();
    await d1;
    await assert.rejects(() => c2, /Transient failure/);

    assert.deepEqual(order, ['connect1:start', 'connect1:end', 'disconnect:run', 'connect2:fail']);

    // Failed connect2 must not leave a stale promise; subsequent connect succeeds
    await connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    assert.equal(order.at(-1), 'connect3:ok');

    // Failed disconnect must not leave a stale promise either
    let failDisconnect = true;
    const flakyDisconnectClient = createMockMongooseClient({
      initialReadyState: 1,
      disconnectImpl: async (connection) => {
        if (failDisconnect) {
          failDisconnect = false;
          throw new Error('Disconnect error');
        }
        connection.readyState = 0;
      },
    });

    await assert.rejects(
      () => disconnectDatabase(logger, { mongooseClient: flakyDisconnectClient }),
      /Disconnect error/,
    );
    await disconnectDatabase(logger, { mongooseClient: flakyDisconnectClient });
    assert.equal(flakyDisconnectClient.calls.disconnect, 2);
  });

  it('aborts pending and subsequent connects when disconnect fails or leaves state 3 until disconnect succeeds', async () => {
    const logger = createSpyLogger();
    const disconnectStarted = createDeferred();
    const disconnectControl = createDeferred();
    let shouldFailDisconnect = true;

    const client = createMockMongooseClient({
      initialReadyState: 1,
      disconnectImpl: async (connection) => {
        if (shouldFailDisconnect) {
          connection.readyState = 3; // Mongoose sets state 3 before doClose; stays 3 if doClose rejects
          disconnectStarted.resolve();
          await disconnectControl.promise;
        } else {
          connection.readyState = 0;
        }
      },
      connectImpl: async (connection) => {
        connection.readyState = 1;
      },
    });

    const d1 = disconnectDatabase(logger, { mongooseClient: client });
    const d2 = disconnectDatabase(logger, { mongooseClient: client });
    assert.equal(d1, d2);

    const c1 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    const c2 = connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    assert.equal(c1, c2);

    await disconnectStarted.promise;
    disconnectControl.reject(new Error('Socket close failed'));

    await assert.rejects(() => d1, /Socket close failed/);
    await assert.rejects(() => c1, /Socket close failed/);
    await assert.rejects(() => c2, /Socket close failed/);
    assert.equal(client.calls.connect.length, 0);
    assert.equal(client.connection.readyState, 3);

    // Sequential connect attempt after failed disconnect must also be blocked while state is unsafe
    await assert.rejects(
      () =>
        connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
          mongooseClient: client,
        }),
      /failed disconnection/,
    );
    assert.equal(client.calls.connect.length, 0);

    // Standalone state-3 connection must be blocked even without a tracked prior disconnect error
    const stuckState3Client = createMockMongooseClient({ initialReadyState: 3 });
    await assert.rejects(
      () =>
        connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
          mongooseClient: stuckState3Client,
        }),
      /disconnecting/,
    );
    assert.equal(stuckState3Client.calls.connect.length, 0);

    // Once a subsequent disconnect completes cleanly (state 0), a new connect succeeds
    shouldFailDisconnect = false;
    await disconnectDatabase(logger, { mongooseClient: client });
    assert.equal(client.connection.readyState, 0);

    await connectDatabase('mongodb://localhost:27017/skin_lesion_agent', logger, {
      mongooseClient: client,
    });
    assert.equal(client.calls.connect.length, 1);
    assert.equal(client.connection.readyState, 1);
  });

  it('uses actual Mongoose connection states without artificial 99:uninitialized mapping', () => {
    const client = createMockMongooseClient({ initialReadyState: 0 });
    assert.deepEqual(getDatabaseStatus({ mongooseClient: client }), {
      readyState: 0,
      status: 'disconnected',
      connected: false,
    });

    client.connection.readyState = 2;
    assert.deepEqual(getDatabaseStatus({ mongooseClient: client }), {
      readyState: 2,
      status: 'connecting',
      connected: false,
    });

    client.connection.readyState = 3;
    assert.deepEqual(getDatabaseStatus({ mongooseClient: client }), {
      readyState: 3,
      status: 'disconnecting',
      connected: false,
    });

    client.connection.readyState = 99;
    assert.deepEqual(getDatabaseStatus({ mongooseClient: client }), {
      readyState: 99,
      status: 'unknown',
      connected: false,
    });
  });
});

describe('Server Startup & Graceful Shutdown Lifecycle', () => {
  it('exits non-zero on invalid MongoDB configuration without leaking URI', async () => {
    let exitCode = null;
    const errors = [];
    const originalError = console.error;
    console.error = (msg) => errors.push(msg);

    try {
      const result = await bootstrap({
        rawEnv: {
          NODE_ENV: 'development',
          PORT: '5055',
          MONGODB_URI: 'mongodb://bad_user:SecretLeak99@/skin_lesion_agent',
          JWT_SECRET: 'local_dev_test_key_987654321',
          FRONTEND_URL: 'http://localhost:5173',
          AGENT_SERVICE_URL: 'http://localhost:8000',
        },
        loadDotenv: false,
        processRef: {
          on() {},
          exit(code) {
            exitCode = code;
          },
        },
      });

      assert.equal(result, null);
      assert.equal(exitCode, 1);
      assert.equal(errors.length, 1);
      assert.equal(errors[0].includes('SecretLeak99'), false);
    } finally {
      console.error = originalError;
    }
  });

  it('connects to MongoDB before starting HTTP server and fails non-zero when DB is unavailable', async () => {
    const events = [];
    const logger = createSpyLogger();
    const env = createTestEnv();

    let exitCode = null;
    const processRef = {
      on() {},
      exit(code) {
        exitCode = code;
      },
    };

    const secretPassword = 'StartupDbSecret77';
    const secretUri = `mongodb://svc:${secretPassword}@mongodb:27017/skin_lesion_agent`;

    await captureRealLoggerOutput(async (_realLogger, lines) => {
      const result = await bootstrap({
        rawEnv: {
          NODE_ENV: 'development',
          PORT: '5055',
          MONGODB_URI: secretUri,
          JWT_SECRET: 'local_dev_test_key_987654321',
          FRONTEND_URL: 'http://localhost:5173',
          AGENT_SERVICE_URL: 'http://localhost:8000',
        },
        loadDotenv: false,
        processRef,
        connectDb: async () => {
          events.push('db:connect:fail');
          const err = new Error(`MongoDB unreachable at ${secretUri}`);
          err.stack = `Error: ${secretUri}\n    at connectDb`;
          throw err;
        },
        createApplication: () => {
          events.push('app:create');
          return {};
        },
        createHttpServer: () => {
          events.push('http:create');
          return {};
        },
      });

      assert.equal(result, null);
      assert.equal(exitCode, 1);
      assert.deepEqual(events, ['db:connect:fail']);
      assert.equal(lines.length, 1);
      const parsed = JSON.parse(lines[0].line);
      assert.equal(parsed.message, 'Failed to start backend server; aborting startup');
      assert.equal(parsed.meta.error.stack, undefined);
      assert.equal(lines[0].line.includes(secretPassword), false);
      assert.equal(lines[0].line.includes(secretUri), false);
    });

    const mockServer = {
      listen(_port, cb) {
        events.push('http:listen');
        cb();
      },
      once() {},
      removeListener() {},
      close(cb) {
        events.push('http:close');
        cb();
      },
    };

    const started = await startServer({
      env,
      logger,
      processRef,
      connectDb: async () => {
        events.push('db:connect:ok');
      },
      disconnectDb: async () => {
        events.push('db:disconnect');
      },
      createApplication: () => ({}),
      createHttpServer: () => mockServer,
    });

    assert.ok(started.server);
    assert.deepEqual(events, ['db:connect:fail', 'db:connect:ok', 'http:listen']);
  });

  it('disconnects MongoDB once if createApplication, createHttpServer, or server.listen fails and logs cleanup errors safely', async () => {
    const env = createTestEnv();
    const processRef = { on() {}, exit() {} };

    // 1. Failure during createApplication
    let disconnects = 0;
    await assert.rejects(
      () =>
        startServer({
          env,
          logger: createSpyLogger(),
          processRef,
          connectDb: async () => {},
          disconnectDb: async () => {
            disconnects += 1;
          },
          createApplication: () => {
            throw new Error('App factory failed');
          },
        }),
      /App factory failed/,
    );
    assert.equal(disconnects, 1);

    // 2. Failure during createHttpServer
    disconnects = 0;
    await assert.rejects(
      () =>
        startServer({
          env,
          logger: createSpyLogger(),
          processRef,
          connectDb: async () => {},
          disconnectDb: async () => {
            disconnects += 1;
          },
          createApplication: () => ({}),
          createHttpServer: () => {
            throw new Error('HTTP server factory failed');
          },
        }),
      /HTTP server factory failed/,
    );
    assert.equal(disconnects, 1);

    // 3. Failure during server.listen AND disconnectDb failure logs safely without hiding original error
    const secretPassword = 'CleanupSecret88';
    const secretUri = `mongodb://admin:${secretPassword}@mongodb:27017/skin_lesion_agent`;
    const spyLogger = createSpyLogger();
    disconnects = 0;

    await assert.rejects(
      () =>
        startServer({
          env,
          logger: spyLogger,
          processRef,
          connectDb: async () => {},
          disconnectDb: async () => {
            disconnects += 1;
            const cleanupErr = new Error(`Disconnect failed for ${secretUri}`);
            cleanupErr.stack = `Error: ${secretUri}\n    at disconnect`;
            throw cleanupErr;
          },
          createApplication: () => ({}),
          createHttpServer: () => {
            const emitter = new EventEmitter();
            emitter.listen = () => {
              emitter.emit('error', new Error('EADDRINUSE'));
            };
            return emitter;
          },
        }),
      /EADDRINUSE/,
    );

    assert.equal(disconnects, 1);
    const cleanupLog = spyLogger.entries.find(
      (e) => e.message === 'Failed to close MongoDB connection after startup failure',
    );
    assert.ok(cleanupLog);
    assertNoCredentialLeak(cleanupLog, secretPassword, secretUri);
  });

  it('closes HTTP server before disconnecting MongoDB deterministically and ignores duplicate signals', async () => {
    const order = [];
    const logger = createSpyLogger();
    const exitCodes = [];
    const httpCloseStarted = createDeferred();
    const httpCloseControl = createDeferred();

    const mockServer = {
      closeIdleConnections() {
        order.push('http:closeIdle');
      },
      close(cb) {
        order.push('http:close');
        httpCloseStarted.resolve();
        httpCloseControl.promise.then(() => {
          order.push('http:closed');
          cb();
        });
      },
    };

    const shutdown = createShutdownHandler({
      server: mockServer,
      disconnectDb: async () => {
        order.push('db:disconnect');
      },
      logger,
      exit(code) {
        exitCodes.push(code);
        order.push(`exit:${code}`);
      },
      timeoutMs: 1000,
    });

    const p1 = shutdown('SIGINT');
    const p2 = shutdown('SIGTERM');

    await httpCloseStarted.promise;
    await flushTurn();
    assert.deepEqual(order, ['http:close', 'http:closeIdle']);

    httpCloseControl.resolve();
    await Promise.all([p1, p2]);

    assert.deepEqual(exitCodes, [0]);
    assert.deepEqual(order, [
      'http:close',
      'http:closeIdle',
      'http:closed',
      'db:disconnect',
      'exit:0',
    ]);
    assert.equal(
      logger.entries.filter((entry) => entry.message.includes('duplicate signal')).length,
      1,
    );
  });

  it('still disconnects MongoDB if HTTP close fails, logs safely, and exits 1 once', async () => {
    const secretPassword = 'ShutdownSecret55';
    const secretUri = `mongodb://admin:${secretPassword}@mongodb:27017/skin_lesion_agent`;
    const spyLogger = createSpyLogger();
    const exitCodes = [];
    let dbDisconnected = false;

    const failingServer = {
      close(cb) {
        const err = new Error(`HTTP close failed (${secretUri})`);
        err.stack = `Error: ${secretUri}\n    at Server.close`;
        cb(err);
      },
    };

    const shutdown = createShutdownHandler({
      server: failingServer,
      disconnectDb: async () => {
        dbDisconnected = true;
      },
      logger: spyLogger,
      exit(code) {
        exitCodes.push(code);
      },
      timeoutMs: 1000,
    });

    await shutdown('SIGTERM');

    assert.equal(dbDisconnected, true);
    assert.deepEqual(exitCodes, [1]);
    const httpErrLog = spyLogger.entries.find(
      (e) => e.message === 'Error closing HTTP server during graceful shutdown',
    );
    assert.ok(httpErrLog);
    assertNoCredentialLeak(httpErrLog, secretPassword, secretUri);
  });

  it('logs DB disconnect failure safely during shutdown and exits 1 once even on timeout', async (t) => {
    const secretPassword = 'ShutdownDbFail66';
    const secretUri = `mongodb://admin:${secretPassword}@mongodb:27017/skin_lesion_agent`;
    const spyLogger = createSpyLogger();
    const exitCodes = [];

    const okServer = {
      close(cb) {
        cb();
      },
    };

    const shutdownDbFail = createShutdownHandler({
      server: okServer,
      disconnectDb: async () => {
        const err = new Error(`DB disconnect failed for ${secretUri}`);
        err.stack = `Error: ${secretUri}\n    at disconnect`;
        throw err;
      },
      logger: spyLogger,
      exit(code) {
        exitCodes.push(code);
      },
      timeoutMs: 1000,
    });

    await shutdownDbFail('SIGINT');

    assert.deepEqual(exitCodes, [1]);
    const dbErrLog = spyLogger.entries.find(
      (e) => e.message === 'Error closing MongoDB connection during graceful shutdown',
    );
    assert.ok(dbErrLog);
    assertNoCredentialLeak(dbErrLog, secretPassword, secretUri);

    // Verify force-shutdown timer calls exit(1) once and subsequent completion does not call exit() again
    t.mock.timers.enable({ apis: ['setTimeout'] });
    const timeoutExitCodes = [];
    const closeControl = createDeferred();
    let resolveCloseCb;

    const stalledServer = {
      close(cb) {
        resolveCloseCb = cb;
      },
    };

    const shutdownTimeout = createShutdownHandler({
      server: stalledServer,
      disconnectDb: async () => {
        await closeControl.promise;
      },
      logger: createSpyLogger(),
      exit(code) {
        timeoutExitCodes.push(code);
      },
      timeoutMs: 500,
    });

    const shutdownPromise = shutdownTimeout('SIGTERM');
    t.mock.timers.tick(500);
    assert.deepEqual(timeoutExitCodes, [1]);

    resolveCloseCb();
    closeControl.resolve();
    await shutdownPromise;
    assert.deepEqual(timeoutExitCodes, [1]);
  });
});
