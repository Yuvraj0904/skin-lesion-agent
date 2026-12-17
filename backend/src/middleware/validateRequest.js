import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';

export function validateRequest(validators = {}) {
  return function validationMiddleware(req, _res, next) {
    const errors = [];

    if (validators.query) {
      errors.push(...validators.query(req.query));
    }
    if (validators.params) {
      errors.push(...validators.params(req.params));
    }
    if (validators.body) {
      errors.push(...validators.body(req.body, req));
    }

    if (errors.length > 0) {
      return next(
        new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'VALIDATION_ERROR',
          message: 'Request validation failed.',
          details: errors,
        }),
      );
    }

    return next();
  };
}
