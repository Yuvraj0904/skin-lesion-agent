import mongoose from 'mongoose';
import { HTTP_STATUS } from '../constants/httpStatus.js';
import { AUTH_COOKIE_NAME } from '../constants/security.js';
import { User } from '../models/user.model.js';
import {
  buildPublicUserPayload,
  extractValidUserId,
  hasValidUserIdentityFields,
} from '../services/auth.service.js';
import { ApiError } from '../utils/ApiError.js';
import { verifyAuthToken } from '../utils/jwt.js';

const OBJECT_ID_HEX_REGEX = /^[a-fA-F0-9]{24}$/;
const MIN_JWT_SECRET_LENGTH = 16;

function createAuthenticationError() {
  return new ApiError({
    statusCode: HTTP_STATUS.UNAUTHORIZED,
    code: 'UNAUTHORIZED',
    message: 'Authentication required. Please sign in to continue.',
  });
}

function isValidJwtConfig(env) {
  return Boolean(
    env &&
      typeof env.jwtSecret === 'string' &&
      env.jwtSecret.length >= MIN_JWT_SECRET_LENGTH &&
      !/\s/.test(env.jwtSecret),
  );
}

function isValidObjectIdString(value) {
  return (
    typeof value === 'string' &&
    OBJECT_ID_HEX_REGEX.test(value) &&
    mongoose.Types.ObjectId.isValid(value)
  );
}

function isValidAuthenticatedUserRecord(userDoc, expectedUserId) {
  if (!hasValidUserIdentityFields(userDoc)) {
    return false;
  }

  const normalizedId = extractValidUserId(userDoc._id);
  return normalizedId !== null && normalizedId.toLowerCase() === expectedUserId.toLowerCase();
}

async function findAuthenticatedUserById(UserModel, userId) {
  const query = UserModel.findById(userId);
  if (!query || typeof query.select !== 'function') {
    throw new Error('UserModel.findById() must return a query supporting .select().');
  }

  // Inclusion projection guarantees sensitive fields (including password) are excluded.
  const selected = query.select('name email createdAt updatedAt');
  return typeof selected?.lean === 'function' ? selected.lean() : selected;
}

/**
 * Create authentication middleware that verifies the HttpOnly JWT cookie,
 * validates the subject ObjectId, confirms the user exists in MongoDB, and
 * attaches a frozen safe user DTO to `req.user`.
 *
 * @param {{ jwtSecret: string }} env
 * @param {{ UserModel?: typeof User, verifyToken?: typeof verifyAuthToken }} [deps]
 * @returns {import('express').RequestHandler}
 */
export function createAuthenticate(env, deps = {}) {
  const safeDeps = deps && typeof deps === 'object' ? deps : {};
  const UserModel = safeDeps.UserModel ?? User;
  const verifyToken = safeDeps.verifyToken ?? verifyAuthToken;

  return async function authenticate(req, _res, next) {
    // Ensure req.user is never left populated from upstream state on failure.
    req.user = undefined;

    if (!isValidJwtConfig(env)) {
      return next(new Error('Authentication token configuration is missing or invalid.'));
    }

    if (typeof UserModel?.findById !== 'function' || typeof verifyToken !== 'function') {
      return next(new Error('Authentication middleware dependencies are invalid.'));
    }

    if (!req.cookies || typeof req.cookies !== 'object') {
      return next(createAuthenticationError());
    }

    const rawToken = req.cookies[AUTH_COOKIE_NAME];
    if (typeof rawToken !== 'string' || rawToken.trim().length === 0) {
      return next(createAuthenticationError());
    }

    let claims;
    try {
      claims = verifyToken(rawToken, env.jwtSecret);
    } catch {
      return next(createAuthenticationError());
    }

    const userId = typeof claims?.sub === 'string' ? claims.sub : '';
    if (!isValidObjectIdString(userId)) {
      return next(createAuthenticationError());
    }

    let userDoc;
    try {
      userDoc = await findAuthenticatedUserById(UserModel, userId);
    } catch (error) {
      return next(error);
    }

    if (userDoc === null || userDoc === undefined) {
      return next(createAuthenticationError());
    }

    if (!isValidAuthenticatedUserRecord(userDoc, userId)) {
      return next(new Error('Malformed user record returned from database.'));
    }

    req.user = buildPublicUserPayload(userDoc);
    return next();
  };
}
