import { HTTP_STATUS } from '../constants/httpStatus.js';
import { registerUser } from '../services/auth.service.js';
import { ApiResponse } from '../utils/ApiResponse.js';
import { asyncHandler } from '../utils/asyncHandler.js';

export function createAuthController(authDeps = {}) {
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
  };
}
