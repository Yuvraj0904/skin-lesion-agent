import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { connectDatabase, disconnectDatabase } from './src/config/db.js';
import { ConfigurationError, loadEnv } from './src/config/env.js';
import { createApp } from './src/app.js';
import { createLogger, redactSensitiveData } from './src/utils/logger.js';

export function createShutdownHandler({
  server,
  disconnectDb = disconnectDatabase,
  logger,
  exit = process.exit,
  timeoutMs = 10000,
} = {}) {
  let shutdownPromise = null;
  let exited = false;

  function finishExit(code) {
    if (exited) {
      return;
    }
    exited = true;
    exit(code);
  }

  return function shutdown(signal) {
    if (shutdownPromise) {
      logger?.warn('Graceful shutdown already in progress; ignoring duplicate signal', { signal });
      return shutdownPromise;
    }

    shutdownPromise = (async () => {
      logger?.info('Graceful shutdown initiated', { signal });

      const forceTimer = setTimeout(() => {
        logger?.error('Forced shutdown after timeout', { signal });
        finishExit(1);
      }, timeoutMs);
      forceTimer.unref?.();

      let httpCloseError = null;
      let dbDisconnectError = null;

      try {
        try {
          await new Promise((resolve, reject) => {
            server.close((error) => {
              if (error) {
                reject(error);
                return;
              }
              resolve();
            });
            server.closeIdleConnections?.();
          });
        } catch (error) {
          httpCloseError = error;
          logger?.error('Error closing HTTP server during graceful shutdown', {
            error: redactSensitiveData(error),
          });
        }

        try {
          await disconnectDb(logger);
        } catch (error) {
          dbDisconnectError = error;
          logger?.error('Error closing MongoDB connection during graceful shutdown', {
            error: redactSensitiveData(error),
          });
        }
      } finally {
        clearTimeout(forceTimer);
      }

      if (httpCloseError || dbDisconnectError) {
        finishExit(1);
        return;
      }

      logger?.info('Backend server shut down cleanly');
      finishExit(0);
    })();

    return shutdownPromise;
  };
}

export async function startServer({
  env,
  logger,
  connectDb = connectDatabase,
  disconnectDb = disconnectDatabase,
  createApplication = createApp,
  createHttpServer = http.createServer,
  processRef = process,
  shutdownTimeoutMs = 10000,
} = {}) {
  await connectDb(env.mongodbUri, logger, { isProduction: env.isProduction });

  let app;
  let server;
  try {
    app = createApplication({ env, logger });
    server = createHttpServer(app);

    // Guard against slowloris / stalled incoming request bodies.
    // Note: server.requestTimeout bounds receiving the request payload, NOT Express handler
    // duration (upstream AI analysis deadlines are enforced by agentClient AbortController timers).
    server.requestTimeout = 30000;
    server.headersTimeout = 15000;
    server.keepAliveTimeout = 5000;

    await new Promise((resolve, reject) => {
      const onListenError = (error) => {
        reject(error);
      };

      server.once('error', onListenError);
      server.listen(env.port, () => {
        server.removeListener('error', onListenError);
        logger?.info('Backend HTTP server listening', {
          port: env.port,
          environment: env.nodeEnv,
          corsAllowedOrigins: env.corsAllowedOrigins,
        });
        resolve();
      });
    });
  } catch (startupError) {
    try {
      await disconnectDb(logger);
    } catch (cleanupError) {
      logger?.error('Failed to close MongoDB connection after startup failure', {
        error: redactSensitiveData(cleanupError),
      });
    }
    throw startupError;
  }

  const shutdown = createShutdownHandler({
    server,
    disconnectDb,
    logger,
    exit: (code) => processRef.exit(code),
    timeoutMs: shutdownTimeoutMs,
  });

  processRef.on('SIGINT', () => shutdown('SIGINT'));
  processRef.on('SIGTERM', () => shutdown('SIGTERM'));

  return { server, app, shutdown };
}

export async function bootstrap({
  rawEnv = process.env,
  loadDotenv = true,
  processRef = process,
  ...deps
} = {}) {
  let env;
  try {
    env = loadEnv(rawEnv, { loadDotenv });
  } catch (error) {
    if (error instanceof ConfigurationError) {
      console.error(
        JSON.stringify({
          timestamp: new Date().toISOString(),
          level: 'error',
          service: 'backend',
          message: error.message,
        }),
      );
      processRef.exit(1);
      return null;
    }
    throw error;
  }

  const logger = createLogger({ service: 'backend', level: env.logLevel });

  try {
    return await startServer({ env, logger, processRef, ...deps });
  } catch (error) {
    logger.error('Failed to start backend server; aborting startup', {
      error: redactSensitiveData(error),
    });
    processRef.exit(1);
    return null;
  }
}

const isEntrypoint =
  Boolean(process.argv[1]) && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isEntrypoint) {
  bootstrap();
}
