import { HTTP_STATUS } from '../constants/httpStatus.js';
import {
  AUTH_COOKIE_NAME,
  buildAuthCookieOptions,
  buildClearAuthCookieOptions,
} from '../constants/security.js';
import { loginUser, registerUser } from '../services/auth.service.js';
import { ApiError } from '../utils/ApiError.js';
import { ApiResponse } from '../utils/ApiResponse.js';
import { asyncHandler } from '../utils/asyncHandler.js';

export function createAuthController(env, authDeps = {}) {
  const safeAuthDeps = authDeps && typeof authDeps === 'object' ? authDeps : {};

  return {
    register: asyncHandler(async (req, res) => {
      const { name, email, password } = req.body;
      const user = await registerUser({ name, email, password }, safeAuthDeps);

      res.status(HTTP_STATUS.CREATED).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.CREATED,
          message: 'User registered successfully.',
          data: { user },
        }),
      );
    }),

    login: asyncHandler(async (req, res) => {
      const { email, password } = req.body;
      const { user, token } = await loginUser({ email, password }, env, safeAuthDeps);

      res.cookie(AUTH_COOKIE_NAME, token, buildAuthCookieOptions(env));
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'User logged in successfully.',
          data: { user },
        }),
      );
    }),

    me: asyncHandler(async (req, res) => {
      if (!req.user || typeof req.user !== 'object') {
        throw new ApiError({
          statusCode: HTTP_STATUS.UNAUTHORIZED,
          code: 'UNAUTHORIZED',
          message: 'Authentication required. Please sign in to continue.',
        });
      }

      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Authenticated user retrieved successfully.',
          data: { user: req.user },
        }),
      );
    }),

    logout: asyncHandler(async (_req, res) => {
      res.clearCookie(AUTH_COOKIE_NAME, buildClearAuthCookieOptions(env));
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'User logged out successfully.',
          data: null,
        }),
      );
    }),
  };
}
