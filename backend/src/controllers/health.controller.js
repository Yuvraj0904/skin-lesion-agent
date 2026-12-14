import { HTTP_STATUS } from '../constants/httpStatus.js';
import { getHealthStatus } from '../services/health.service.js';
import { ApiResponse } from '../utils/ApiResponse.js';
import { asyncHandler } from '../utils/asyncHandler.js';

export function createHealthController(env) {
  return {
    getHealth: asyncHandler(async (_req, res) => {
      const healthData = getHealthStatus(env);
      const message =
        healthData.status === 'ok'
          ? 'Backend service is healthy.'
          : 'Backend service is running in degraded mode (database disconnected).';

      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message,
          data: healthData,
        }),
      );
    }),
  };
}
