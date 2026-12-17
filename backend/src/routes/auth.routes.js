import { Router } from 'express';
import { createAuthController } from '../controllers/auth.controller.js';
import { createAuthenticate } from '../middleware/authenticate.js';
import {
  createGeneralRateLimiter,
  createStrictRateLimiter,
} from '../middleware/rateLimiter.js';
import { validateRequest } from '../middleware/validateRequest.js';
import {
  validateLoginBody,
  validateLogoutBody,
  validateRegisterBody,
} from '../validators/auth.validator.js';
import { rejectUnexpectedQueryParams } from '../validators/common.validator.js';

export function createAuthRoutes(env, authDeps = {}) {
  const router = Router();
  const safeAuthDeps = authDeps && typeof authDeps === 'object' ? authDeps : {};
  const authController = createAuthController(env, safeAuthDeps);
  const authenticate = safeAuthDeps.authenticate ?? createAuthenticate(env, safeAuthDeps);
  const registerRateLimiter =
    safeAuthDeps.registerRateLimiter ?? safeAuthDeps.rateLimiter ?? createStrictRateLimiter(env);
  const loginRateLimiter =
    safeAuthDeps.loginRateLimiter ?? safeAuthDeps.rateLimiter ?? createStrictRateLimiter(env);
  const logoutRateLimiter =
    safeAuthDeps.logoutRateLimiter ?? createGeneralRateLimiter(env);

  router.post(
    '/register',
    registerRateLimiter,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      body: validateRegisterBody,
    }),
    authController.register,
  );

  router.post(
    '/login',
    loginRateLimiter,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      body: validateLoginBody,
    }),
    authController.login,
  );

  router.post(
    '/logout',
    logoutRateLimiter,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      body: validateLogoutBody,
    }),
    authController.logout,
  );

  router.get(
    '/me',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
    }),
    authenticate,
    authController.me,
  );

  return router;
}
