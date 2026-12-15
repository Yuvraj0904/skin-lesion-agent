import { Router } from 'express';
import { createHealthRoutes } from './health.routes.js';

export function createApiRouter(env, deps = {}) {
  const router = Router();
  router.use('/', createHealthRoutes(env, deps.health));
  return router;
}
