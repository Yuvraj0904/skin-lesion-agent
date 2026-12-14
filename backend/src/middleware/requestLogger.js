import crypto from 'node:crypto';
import { sanitizeRequestPath } from '../utils/logger.js';

export function createRequestLogger(logger) {
  return function requestLogger(req, res, next) {
    const startTime = process.hrtime.bigint();
    const incomingRequestId = req.get('X-Request-Id');
    const requestId =
      incomingRequestId && /^[a-zA-Z0-9_-]{8,64}$/.test(incomingRequestId)
        ? incomingRequestId
        : crypto.randomUUID();

    req.requestId = requestId;
    res.setHeader('X-Request-Id', requestId);

    res.on('finish', () => {
      const durationMs = Number(process.hrtime.bigint() - startTime) / 1_000_000;
      const meta = {
        requestId,
        method: req.method,
        // Never log query strings (req.originalUrl may contain tokens or sensitive parameters)
        path: sanitizeRequestPath(req.originalUrl || req.url),
        statusCode: res.statusCode,
        durationMs: Number(durationMs.toFixed(2)),
        ip: req.ip,
      };

      if (res.statusCode >= 500) {
        logger.error('HTTP request failed', meta);
      } else if (res.statusCode >= 400) {
        logger.warn('HTTP request rejected', meta);
      } else {
        logger.info('HTTP request completed', meta);
      }
    });

    next();
  };
}
