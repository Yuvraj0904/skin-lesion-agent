import { Router } from 'express';
import { createHealthController } from '../controllers/health.controller.js';
import { validateRequest } from '../middleware/validateRequest.js';
import { rejectUnexpectedQueryParams } from '../validators/common.validator.js';

export function createHealthRoutes(env, healthDeps = {}) {
  const router = Router();
  const healthController = createHealthController(env, healthDeps);
  const rejectQueryParams = validateRequest({ query: rejectUnexpectedQueryParams([]) });

  router.get('/health', rejectQueryParams, healthController.getHealth);
  router.get('/health/live', rejectQueryParams, healthController.getLiveness);
  router.get('/health/ready', rejectQueryParams, healthController.getReadiness);

  return router;
}
