import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';
import { sanitizeRequestPath } from '../utils/logger.js';

export function notFoundHandler(req, _res, next) {
  const safePath = sanitizeRequestPath(req.originalUrl || req.url);
  next(
    new ApiError({
      statusCode: HTTP_STATUS.NOT_FOUND,
      code: 'RESOURCE_NOT_FOUND',
      message: `Route ${req.method} ${safePath} was not found.`,
    }),
  );
}

export function createErrorHandler(logger) {
  return function errorHandler(err, req, res, _next) {
    let statusCode = HTTP_STATUS.INTERNAL_SERVER_ERROR;
    let code = 'INTERNAL_ERROR';
    let message = 'An unexpected internal server error occurred.';
    let details;

    if (err instanceof ApiError) {
      statusCode = err.statusCode;
      code = err.code;
      message = err.message;
      details = err.details;
    } else if (err instanceof SyntaxError && err.status === 400 && 'body' in err) {
      statusCode = HTTP_STATUS.BAD_REQUEST;
      code = 'INVALID_JSON';
      message = 'Malformed JSON request payload.';
    } else if (err?.type === 'entity.too.large') {
      statusCode = HTTP_STATUS.PAYLOAD_TOO_LARGE;
      code = 'PAYLOAD_TOO_LARGE';
      message = 'Request payload exceeds the maximum allowed size.';
    }

    const logMeta = {
      requestId: req.requestId,
      method: req.method,
      path: sanitizeRequestPath(req.originalUrl || req.url),
      statusCode,
      code,
      error: err,
    };

    if (statusCode >= 500) {
      logger.error('Unhandled application error', logMeta);
    } else {
      logger.warn('Operational request error', logMeta);
    }

    const errorPayload = {
      code,
      message,
      requestId: req.requestId,
    };

    if (details !== undefined) {
      errorPayload.details = details;
    }

    res.status(statusCode).json({
      success: false,
      error: errorPayload,
    });
  };
}
