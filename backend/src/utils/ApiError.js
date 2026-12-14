import { HTTP_STATUS } from '../constants/httpStatus.js';

export class ApiError extends Error {
  constructor({
    statusCode = HTTP_STATUS.INTERNAL_SERVER_ERROR,
    code = 'INTERNAL_ERROR',
    message = 'An unexpected error occurred.',
    details = undefined,
    isOperational = true,
  }) {
    super(message);
    this.name = 'ApiError';
    this.statusCode = statusCode;
    this.code = code;
    this.details = details;
    this.isOperational = isOperational;
    Error.captureStackTrace?.(this, this.constructor);
  }
}
