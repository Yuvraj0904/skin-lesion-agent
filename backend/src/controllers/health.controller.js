import { HTTP_STATUS } from '../constants/httpStatus.js';
import {
  getHealthStatus,
  getLivenessStatus,
  getReadinessStatus,
} from '../services/health.service.js';
import { ApiResponse } from '../utils/ApiResponse.js';
import { asyncHandler } from '../utils/asyncHandler.js';

export function createHealthController(env, healthDeps = {}) {
  return {
    getHealth: asyncHandler(async (_req, res) => {
      const healthData = await getHealthStatus(env, healthDeps);
      const message =
        healthData.status === 'ok'
          ? 'Backend service is healthy.'
          : 'Backend service is running in degraded mode (database unavailable).';

      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message,
          data: healthData,
        }),
      );
    }),

    getLiveness: asyncHandler(async (_req, res) => {
      const livenessData = getLivenessStatus(env);

      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Backend service is alive.',
          data: livenessData,
        }),
      );
    }),

    getReadiness: asyncHandler(async (_req, res) => {
      const readinessData = await getReadinessStatus(env, healthDeps);
      const statusCode = readinessData.ready
        ? HTTP_STATUS.OK
        : HTTP_STATUS.SERVICE_UNAVAILABLE;
      const message = readinessData.ready
        ? 'Backend service is ready.'
        : 'Backend service is not ready (database unavailable).';

      res.status(statusCode).json(
        new ApiResponse({
          statusCode,
          message,
          data: readinessData,
        }),
      );
    }),
  };
}
