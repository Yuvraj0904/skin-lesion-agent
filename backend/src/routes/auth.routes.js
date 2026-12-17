import { Router } from 'express';
import { createAuthController } from '../controllers/auth.controller.js';
import { createStrictRateLimiter } from '../middleware/rateLimiter.js';
import { validateRequest } from '../middleware/validateRequest.js';
import { validateRegisterBody } from '../validators/auth.validator.js';
import { rejectUnexpectedQueryParams } from '../validators/common.validator.js';

export function createAuthRoutes(env, authDeps = {}) {
  const router = Router();
  const safeAuthDeps = authDeps && typeof authDeps === 'object' ? authDeps : {};
  const authController = createAuthController(safeAuthDeps);
  const authRateLimiter = safeAuthDeps.rateLimiter ?? createStrictRateLimiter(env);

  router.post(
    '/register',
    authRateLimiter,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      body: validateRegisterBody,
    }),
    authController.register,
  );

  return router;
}
