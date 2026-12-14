import { Router } from 'express';
import { createHealthRoutes } from './health.routes.js';

export function createApiRouter(env) {
  const router = Router();
  router.use('/', createHealthRoutes(env));
  return router;
}
