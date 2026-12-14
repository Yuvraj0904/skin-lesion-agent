import rateLimit from 'express-rate-limit';
import { HTTP_STATUS } from '../constants/httpStatus.js';

function createRateLimitHandler(message) {
  return (req, res) => {
    res.status(HTTP_STATUS.TOO_MANY_REQUESTS).json({
      success: false,
      error: {
        code: 'RATE_LIMIT_EXCEEDED',
        message,
        requestId: req.requestId,
      },
    });
  };
}

export function createGeneralRateLimiter(env, overrides = {}) {
  return rateLimit({
    windowMs: overrides.windowMs ?? env.rateLimit.windowMs,
    max: overrides.max ?? env.rateLimit.maxRequests,
    standardHeaders: true,
    legacyHeaders: false,
    handler: createRateLimitHandler('Too many requests from this client. Please try again later.'),
  });
}

export function createStrictRateLimiter(env, overrides = {}) {
  return rateLimit({
    windowMs: overrides.windowMs ?? env.rateLimit.windowMs,
    max: overrides.max ?? env.rateLimit.authMaxRequests,
    standardHeaders: true,
    legacyHeaders: false,
    handler: createRateLimitHandler('Rate limit exceeded for sensitive operation. Please try again later.'),
  });
}
