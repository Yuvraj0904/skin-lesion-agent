import { HTTP_STATUS } from '../constants/httpStatus.js';
import { User, normalizeEmail } from '../models/user.model.js';
import { ApiError } from '../utils/ApiError.js';

const DUPLICATE_KEY_ERROR_CODES = new Set([11000, 11001]);

function isDuplicateKeyError(error) {
  if (!error || typeof error !== 'object') {
    return false;
  }

  return (
    DUPLICATE_KEY_ERROR_CODES.has(error.code) ||
    DUPLICATE_KEY_ERROR_CODES.has(error.cause?.code)
  );
}

async function findExistingUserByEmail(UserModel, normalizedEmail) {
  const query = UserModel.findOne({ email: normalizedEmail });
  if (query && typeof query.select === 'function') {
    const selected = query.select('_id');
    return typeof selected?.lean === 'function' ? selected.lean() : selected;
  }
  return query;
}

function buildPublicUserPayload(userDoc) {
  return {
    id: String(userDoc._id),
    name: userDoc.name,
    email: userDoc.email,
    createdAt: userDoc.createdAt,
    updatedAt: userDoc.updatedAt,
  };
}

function createEmailConflictError() {
  return new ApiError({
    statusCode: HTTP_STATUS.CONFLICT,
    code: 'EMAIL_ALREADY_EXISTS',
    message: 'An account with this email address already exists.',
  });
}

/**
 * Register a new DermaGuard AI user account.
 *
 * Password hashing is delegated exclusively to the User model pre-save hook.
 * Concurrent duplicate registrations are safely mapped to 409 Conflict via
 * MongoDB unique index error handling (E11000).
 *
 * @param {{ name: string, email: string, password: string }} input
 * @param {{ UserModel?: typeof User }} [deps]
 * @returns {Promise<{ id: string, name: string, email: string, createdAt: Date, updatedAt: Date }>}
 */
export async function registerUser({ name, email, password }, deps = {}) {
  if (typeof name !== 'string' || typeof email !== 'string' || typeof password !== 'string') {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'VALIDATION_ERROR',
      message: 'User registration validation failed.',
    });
  }

  const UserModel = deps?.UserModel ?? User;
  const normalizedName = name.trim();
  const normalizedEmail = normalizeEmail(email);

  const existingUser = await findExistingUserByEmail(UserModel, normalizedEmail);
  if (existingUser) {
    throw createEmailConflictError();
  }

  let createdUser;
  try {
    createdUser = await UserModel.create({
      name: normalizedName,
      email: normalizedEmail,
      password,
    });
  } catch (error) {
    if (isDuplicateKeyError(error)) {
      throw createEmailConflictError();
    }

    if (error?.name === 'ValidationError') {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'VALIDATION_ERROR',
        message: 'User registration validation failed.',
      });
    }

    throw error;
  }

  return buildPublicUserPayload(createdUser);
}
