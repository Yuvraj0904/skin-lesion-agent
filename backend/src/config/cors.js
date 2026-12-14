import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';

export function createCorsOptions(allowedOrigins) {
  const allowlist = new Set(allowedOrigins);

  return {
    origin(origin, callback) {
      // Allow requests without an Origin header (e.g., server-to-server health checks, curl, supertest)
      if (!origin) {
        return callback(null, true);
      }

      if (allowlist.has(origin)) {
        return callback(null, true);
      }

      return callback(
        new ApiError({
          statusCode: HTTP_STATUS.FORBIDDEN,
          code: 'CORS_ORIGIN_DENIED',
          message: 'Origin is not permitted by CORS policy.',
        }),
      );
    },
    credentials: true,
    methods: ['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS'],
    allowedHeaders: ['Content-Type', 'Authorization', 'X-Request-Id'],
    exposedHeaders: ['X-Request-Id', 'RateLimit-Limit', 'RateLimit-Remaining', 'RateLimit-Reset'],
    maxAge: 600,
  };
}
