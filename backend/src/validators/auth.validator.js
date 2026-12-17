import { hasDisallowedKeys } from '../middleware/sanitize.js';
import {
  USER_CONSTRAINTS,
  hasControlChars,
  isValidEmail,
} from '../models/user.model.js';

const ALLOWED_REGISTER_FIELDS = new Set(['name', 'email', 'password']);
const ALLOWED_LOGIN_FIELDS = new Set(['email', 'password']);
const ALLOWED_LOGOUT_FIELDS = new Set();

function buildBodyError(field, message) {
  return {
    location: 'body',
    field,
    message,
  };
}

function validateBodyEnvelope(body, req, allowedFields) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return {
      isObject: false,
      errors: [buildBodyError('body', 'Request body must be a JSON object.')],
    };
  }

  const errors = [];

  if (req?.bodyHadDisallowedKeys || hasDisallowedKeys(body)) {
    errors.push(
      buildBodyError('body', 'Request body contains prohibited operator or prototype keys.'),
    );
  }

  for (const field of Object.keys(body)) {
    if (!allowedFields.has(field)) {
      errors.push(buildBodyError(field, `Unexpected request property "${field}".`));
    }
  }

  return { isObject: true, errors };
}

function validateNameField(rawName) {
  if (rawName === undefined || rawName === null) {
    return buildBodyError('name', 'Name is required.');
  }

  if (typeof rawName !== 'string') {
    return buildBodyError('name', 'Name must be a string.');
  }

  const trimmed = rawName.trim();
  if (trimmed.length === 0) {
    return buildBodyError('name', 'Name is required.');
  }

  if (trimmed.length < USER_CONSTRAINTS.NAME_MIN_LENGTH) {
    return buildBodyError(
      'name',
      `Name must be at least ${USER_CONSTRAINTS.NAME_MIN_LENGTH} characters long.`,
    );
  }

  if (trimmed.length > USER_CONSTRAINTS.NAME_MAX_LENGTH) {
    return buildBodyError(
      'name',
      `Name must not exceed ${USER_CONSTRAINTS.NAME_MAX_LENGTH} characters.`,
    );
  }

  if (hasControlChars(rawName)) {
    return buildBodyError('name', 'Name must contain valid non-control characters.');
  }

  return null;
}

function validateEmailField(rawEmail) {
  if (rawEmail === undefined || rawEmail === null) {
    return buildBodyError('email', 'Email is required.');
  }

  if (typeof rawEmail !== 'string') {
    return buildBodyError('email', 'Email must be a string.');
  }

  const trimmed = rawEmail.trim();
  if (trimmed.length === 0) {
    return buildBodyError('email', 'Email is required.');
  }

  if (trimmed.length > USER_CONSTRAINTS.EMAIL_MAX_LENGTH) {
    return buildBodyError(
      'email',
      `Email must not exceed ${USER_CONSTRAINTS.EMAIL_MAX_LENGTH} characters.`,
    );
  }

  if (!isValidEmail(trimmed)) {
    return buildBodyError('email', 'Please provide a valid email address.');
  }

  return null;
}

function validateBasePasswordField(rawPassword) {
  if (rawPassword === undefined || rawPassword === null) {
    return buildBodyError('password', 'Password is required.');
  }

  if (typeof rawPassword !== 'string') {
    return buildBodyError('password', 'Password must be a string.');
  }

  if (rawPassword.length === 0) {
    return buildBodyError('password', 'Password is required.');
  }

  if (rawPassword.trim().length === 0) {
    return buildBodyError('password', 'Password cannot be empty or whitespace only.');
  }

  if (rawPassword.includes('\0')) {
    return buildBodyError('password', 'Password must not contain null bytes.');
  }

  return null;
}

function validatePasswordField(rawPassword) {
  const baseError = validateBasePasswordField(rawPassword);
  if (baseError) {
    return baseError;
  }

  if (rawPassword.length < USER_CONSTRAINTS.PASSWORD_MIN_LENGTH) {
    return buildBodyError(
      'password',
      `Password must be at least ${USER_CONSTRAINTS.PASSWORD_MIN_LENGTH} characters long.`,
    );
  }

  if (rawPassword.length > USER_CONSTRAINTS.PASSWORD_MAX_LENGTH) {
    return buildBodyError(
      'password',
      `Password must not exceed ${USER_CONSTRAINTS.PASSWORD_MAX_LENGTH} characters.`,
    );
  }

  if (Buffer.byteLength(rawPassword, 'utf8') > USER_CONSTRAINTS.PASSWORD_MAX_BYTES) {
    return buildBodyError(
      'password',
      `Password must not exceed ${USER_CONSTRAINTS.PASSWORD_MAX_BYTES} bytes.`,
    );
  }

  return null;
}

/**
 * Validate POST /api/auth/register JSON payload before any database operation.
 *
 * @param {unknown} body
 * @param {{ bodyHadDisallowedKeys?: boolean }} [req]
 * @returns {Array<{ location: string, field: string, message: string }>}
 */
export function validateRegisterBody(body, req = undefined) {
  const { isObject, errors } = validateBodyEnvelope(body, req, ALLOWED_REGISTER_FIELDS);
  if (!isObject) {
    return errors;
  }

  const nameError = validateNameField(body.name);
  if (nameError) {
    errors.push(nameError);
  }

  const emailError = validateEmailField(body.email);
  if (emailError) {
    errors.push(emailError);
  }

  const passwordError = validatePasswordField(body.password);
  if (passwordError) {
    errors.push(passwordError);
  }

  return errors;
}

/**
 * Validate POST /api/auth/login JSON payload before any database operation.
 *
 * @param {unknown} body
 * @param {{ bodyHadDisallowedKeys?: boolean }} [req]
 * @returns {Array<{ location: string, field: string, message: string }>}
 */
export function validateLoginBody(body, req = undefined) {
  const { isObject, errors } = validateBodyEnvelope(body, req, ALLOWED_LOGIN_FIELDS);
  if (!isObject) {
    return errors;
  }

  const emailError = validateEmailField(body.email);
  if (emailError) {
    errors.push(emailError);
  }

  const passwordError = validateBasePasswordField(body.password);
  if (passwordError) {
    errors.push(passwordError);
  }

  return errors;
}

/**
 * Validate POST /api/auth/logout payload (allows empty body/{}, rejects unexpected fields/operators).
 *
 * @param {unknown} body
 * @param {{ bodyHadDisallowedKeys?: boolean }} [req]
 * @returns {Array<{ location: string, field: string, message: string }>}
 */
export function validateLogoutBody(body, req = undefined) {
  if (body === undefined) {
    return req?.bodyHadDisallowedKeys
      ? [buildBodyError('body', 'Request body contains prohibited operator or prototype keys.')]
      : [];
  }

  const { errors } = validateBodyEnvelope(body, req, ALLOWED_LOGOUT_FIELDS);
  return errors;
}
