import bcrypt from 'bcryptjs';
import { HTTP_STATUS } from '../constants/httpStatus.js';
import { USER_CONSTRAINTS, User, normalizeEmail } from '../models/user.model.js';
import { ApiError } from '../utils/ApiError.js';
import { signAuthToken } from '../utils/jwt.js';

const DUPLICATE_KEY_ERROR_CODES = new Set([11000, 11001]);
// Precomputed 12-round bcrypt hash used only to equalize timing on unknown-email logins.
const DUMMY_BCRYPT_HASH = '$2b$12$mchKtgFqeLt78Ztje7qAAuBDIiJzV3XX0jTz2u5Rn8dn4IUBiOi8m';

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

export function extractValidUserId(rawId) {
  if (typeof rawId === 'string') {
    const trimmed = rawId.trim();
    return trimmed.length > 0 ? trimmed : null;
  }

  if (rawId !== null && typeof rawId === 'object' && typeof rawId.toHexString === 'function') {
    const hex = rawId.toHexString();
    return typeof hex === 'string' && hex.trim().length > 0 ? hex.trim() : null;
  }

  return null;
}

export function hasValidUserIdentityFields(userDoc) {
  if (!userDoc || typeof userDoc !== 'object' || Array.isArray(userDoc)) {
    return false;
  }

  return (
    extractValidUserId(userDoc._id) !== null &&
    typeof userDoc.name === 'string' &&
    userDoc.name.trim().length > 0 &&
    typeof userDoc.email === 'string' &&
    userDoc.email.trim().length > 0
  );
}

export function buildPublicUserPayload(userDoc) {
  if (!hasValidUserIdentityFields(userDoc)) {
    throw new Error('Cannot build public user payload from malformed user record.');
  }

  return Object.freeze({
    id: extractValidUserId(userDoc._id),
    name: userDoc.name,
    email: userDoc.email,
    createdAt: userDoc.createdAt,
    updatedAt: userDoc.updatedAt,
  });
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

function createInvalidCredentialsError() {
  return new ApiError({
    statusCode: HTTP_STATUS.UNAUTHORIZED,
    code: 'INVALID_CREDENTIALS',
    message: 'Invalid email or password.',
  });
}

async function findUserForLoginByEmail(UserModel, normalizedEmail) {
  const query = UserModel.findOne({ email: normalizedEmail });
  if (!query || typeof query.select !== 'function') {
    throw new Error('UserModel.findOne() must return a query supporting .select("+password").');
  }

  return query.select('+password');
}

function isValidLoginUserRecord(userDoc) {
  return (
    hasValidUserIdentityFields(userDoc) &&
    typeof userDoc.password === 'string' &&
    userDoc.password.length > 0 &&
    typeof userDoc.comparePassword === 'function'
  );
}

async function mitigateMissingUserTiming(password) {
  if (
    typeof password === 'string' &&
    password.length > 0 &&
    !password.includes('\0') &&
    Buffer.byteLength(password, 'utf8') <= USER_CONSTRAINTS.PASSWORD_MAX_BYTES
  ) {
    await bcrypt.compare(password, DUMMY_BCRYPT_HASH);
  }
}

/**
 * Authenticate a DermaGuard AI user with email and password and issue a signed JWT.
 *
 * @param {{ email: string, password: string }} input
 * @param {{ jwtSecret: string, cookie: { maxAgeMs: number } }} env
 * @param {{ UserModel?: typeof User, signToken?: typeof signAuthToken }} [deps]
 * @returns {Promise<{ user: { id: string, name: string, email: string, createdAt: Date, updatedAt: Date }, token: string }>}
 */
export async function loginUser({ email, password }, env, deps = {}) {
  if (
    typeof email !== 'string' ||
    typeof password !== 'string' ||
    email.trim().length === 0 ||
    password.length === 0 ||
    password.trim().length === 0 ||
    password.includes('\0')
  ) {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'VALIDATION_ERROR',
      message: 'User login validation failed.',
    });
  }

  if (
    !env ||
    typeof env.jwtSecret !== 'string' ||
    env.jwtSecret.length === 0 ||
    typeof env.cookie?.maxAgeMs !== 'number' ||
    !Number.isFinite(env.cookie.maxAgeMs) ||
    env.cookie.maxAgeMs < 1000
  ) {
    throw new Error('Authentication token configuration is missing or invalid.');
  }

  const UserModel = deps?.UserModel ?? User;
  const signToken = deps?.signToken ?? signAuthToken;
  if (typeof UserModel?.findOne !== 'function' || typeof signToken !== 'function') {
    throw new Error('Authentication service dependencies are invalid.');
  }
  const normalizedEmail = normalizeEmail(email);

  const userDoc = await findUserForLoginByEmail(UserModel, normalizedEmail);
  if (userDoc === null || userDoc === undefined) {
    await mitigateMissingUserTiming(password);
    throw createInvalidCredentialsError();
  }

  if (!isValidLoginUserRecord(userDoc)) {
    throw new Error('Malformed user record returned from database.');
  }

  const isPasswordValid = await userDoc.comparePassword(password);
  if (typeof isPasswordValid !== 'boolean') {
    throw new Error('Password verification returned an invalid result.');
  }

  if (isPasswordValid !== true) {
    throw createInvalidCredentialsError();
  }

  const user = buildPublicUserPayload(userDoc);
  const token = signToken({
    subject: user.id,
    jwtSecret: env.jwtSecret,
    expiresInMs: env.cookie.maxAgeMs,
  });

  return { user, token };
}
