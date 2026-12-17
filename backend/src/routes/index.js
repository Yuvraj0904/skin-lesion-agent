import { Router } from 'express';
import { createAuthRoutes } from './auth.routes.js';
import { createHealthRoutes } from './health.routes.js';

export function createApiRouter(env, deps = {}) {
  const router = Router();
  router.use('/', createHealthRoutes(env, deps.health));
  router.use('/auth', createAuthRoutes(env, deps.auth));
  return router;
}
