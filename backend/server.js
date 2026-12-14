import http from 'node:http';
import { connectDatabase, disconnectDatabase } from './src/config/db.js';
import { ConfigurationError, loadEnv } from './src/config/env.js';
import { createApp } from './src/app.js';
import { createLogger } from './src/utils/logger.js';

async function bootstrap() {
  let env;
  try {
    env = loadEnv(process.env, { loadDotenv: true });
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
      process.exit(1);
    }
    throw error;
  }

  const logger = createLogger({ service: 'backend', level: env.logLevel });

  try {
    await connectDatabase(env.mongodbUri, logger);
  } catch (error) {
    if (env.isProduction) {
      logger.error('Failed to connect to MongoDB in production; aborting startup', { error });
      process.exit(1);
    }
    logger.warn('MongoDB unavailable during development startup; continuing in degraded mode', { error });
  }

  const app = createApp({ env, logger });
  const server = http.createServer(app);

  // Guard against slowloris / stalled connections
  server.requestTimeout = 30000;
  server.headersTimeout = 15000;
  server.keepAliveTimeout = 5000;

  server.listen(env.port, () => {
    logger.info('Backend HTTP server listening', {
      port: env.port,
      environment: env.nodeEnv,
      corsAllowedOrigins: env.corsAllowedOrigins,
    });
  });

  async function shutdown(signal) {
    logger.info('Graceful shutdown initiated', { signal });
    server.close(async () => {
      try {
        await disconnectDatabase(logger);
        logger.info('Backend server shut down cleanly');
        process.exit(0);
      } catch (error) {
        logger.error('Error during graceful shutdown', { error });
        process.exit(1);
      }
    });

    setTimeout(() => {
      logger.error('Forced shutdown after timeout');
      process.exit(1);
    }, 10000).unref();
  }

  process.on('SIGINT', () => shutdown('SIGINT'));
  process.on('SIGTERM', () => shutdown('SIGTERM'));
}

bootstrap();
