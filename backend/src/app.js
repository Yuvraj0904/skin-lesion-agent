import cookieParser from 'cookie-parser';
import cors from 'cors';
import express from 'express';
import helmet from 'helmet';
import { createCorsOptions } from './config/cors.js';
import { REQUEST_BODY_LIMITS } from './constants/security.js';
import { createErrorHandler, notFoundHandler } from './middleware/errorHandler.js';
import { createGeneralRateLimiter } from './middleware/rateLimiter.js';
import { createRequestLogger } from './middleware/requestLogger.js';
import { sanitizeRequest } from './middleware/sanitize.js';
import { createApiRouter } from './routes/index.js';
import { createLogger } from './utils/logger.js';

export function createApp({
  env,
  logger = createLogger({ level: env.logLevel }),
  rateLimiter,
  healthDeps,
  authDeps,
  lesionDeps,
} = {}) {
  const app = express();

  app.disable('x-powered-by');
  if (env.trustProxy > 0) {
    app.set('trust proxy', env.trustProxy);
  }

  // 1. Request correlation & structured logging
  app.use(createRequestLogger(logger));

  // 2. Security headers
  app.use(
    helmet({
      contentSecurityPolicy: {
        directives: {
          defaultSrc: ["'none'"],
          frameAncestors: ["'none'"],
        },
      },
      crossOriginResourcePolicy: { policy: 'same-site' },
      hsts: env.isProduction
        ? { maxAge: 31536000, includeSubDomains: true, preload: true }
        : false,
      referrerPolicy: { policy: 'strict-origin-when-cross-origin' },
    }),
  );

  // 3. Strict CORS allowlisting
  app.use(cors(createCorsOptions(env.corsAllowedOrigins)));

  // 4. Body size limits & cookie parsing
  app.use(express.json({ limit: REQUEST_BODY_LIMITS.JSON_LIMIT }));
  app.use(express.urlencoded({ extended: false, limit: REQUEST_BODY_LIMITS.URLENCODED_LIMIT }));
  app.use(cookieParser());

  // 5. NoSQL injection & prototype pollution protection
  app.use(sanitizeRequest);

  // 6. Rate limiting for API routes
  const apiRateLimiter = rateLimiter ?? createGeneralRateLimiter(env);
  app.use('/api', apiRateLimiter);

  // 7. Application routes
  app.use(
    '/api',
    createApiRouter(env, { health: healthDeps, auth: authDeps, lesions: { logger, ...lesionDeps } }),
  );

  // 8. 404 & centralized error handling
  app.use(notFoundHandler);
  app.use(createErrorHandler(logger));

  return app;
}
