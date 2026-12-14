import { Router } from 'express';
import { createHealthController } from '../controllers/health.controller.js';
import { validateRequest } from '../middleware/validateRequest.js';
import { rejectUnexpectedQueryParams } from '../validators/common.validator.js';

export function createHealthRoutes(env) {
  const router = Router();
  const healthController = createHealthController(env);

  router.get(
    '/health',
    validateRequest({ query: rejectUnexpectedQueryParams([]) }),
    healthController.getHealth,
  );

  return router;
}
