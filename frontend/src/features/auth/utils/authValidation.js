import { ROUTES } from '../../../constants/routes.js';

export const AUTH_CONSTRAINTS = Object.freeze({
  NAME_MIN_LENGTH: 2,
  NAME_MAX_LENGTH: 100,
  EMAIL_MAX_LENGTH: 254,
  PASSWORD_MIN_LENGTH: 8,
  PASSWORD_MAX_LENGTH: 72,
  PASSWORD_MAX_BYTES: 72,
});

const CONTROL_CHARS_REGEX = /[\x00-\x1f\x7f]/;
const EMAIL_LOCAL_PART_REGEX = /^[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+$/;
const DOMAIN_LABEL_REGEX = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$/;
const TLD_REGEX = /^(?:[a-zA-Z]{2,}|xn--[a-zA-Z0-9-]+)$/;
const utf8Encoder = new TextEncoder();

export function isValidEmailFormat(value) {
  if (typeof value !== 'string') {
    return false;
  }

  const trimmed = value.trim();
  if (
    trimmed.length === 0 ||
    trimmed.length > AUTH_CONSTRAINTS.EMAIL_MAX_LENGTH ||
    /\s/.test(trimmed) ||
    CONTROL_CHARS_REGEX.test(trimmed)
  ) {
    return false;
  }

  const parts = trimmed.split('@');
  if (parts.length !== 2) {
    return false;
  }

  const [localPart, domainPart] = parts;
  if (
    !localPart ||
    localPart.length > 64 ||
    localPart.startsWith('.') ||
    localPart.endsWith('.') ||
    localPart.includes('..') ||
    !EMAIL_LOCAL_PART_REGEX.test(localPart)
  ) {
    return false;
  }

  if (
    !domainPart ||
    domainPart.length > 253 ||
    domainPart.startsWith('.') ||
    domainPart.endsWith('.') ||
    domainPart.includes('..')
  ) {
    return false;
  }

  const labels = domainPart.split('.');
  if (labels.length < 2) {
    return false;
  }

  if (!labels.every((label) => DOMAIN_LABEL_REGEX.test(label))) {
    return false;
  }

  return TLD_REGEX.test(labels[labels.length - 1]);
}

function validateEmailField(email) {
  if (typeof email !== 'string' || email.trim().length === 0) {
    return 'Email is required.';
  }
  if (email.trim().length > AUTH_CONSTRAINTS.EMAIL_MAX_LENGTH) {
    return `Email must not exceed ${AUTH_CONSTRAINTS.EMAIL_MAX_LENGTH} characters.`;
  }
  if (!isValidEmailFormat(email)) {
    return 'Please enter a valid email address.';
  }
  return '';
}

export function validateLoginForm({ email, password }) {
  const fieldErrors = {};

  const emailError = validateEmailField(email);
  if (emailError) {
    fieldErrors.email = emailError;
  }

  if (typeof password !== 'string' || password.length === 0) {
    fieldErrors.password = 'Password is required.';
  } else if (password.trim().length === 0) {
    fieldErrors.password = 'Password cannot be empty or whitespace only.';
  } else if (password.includes('\0')) {
    fieldErrors.password = 'Password contains invalid characters.';
  }

  return fieldErrors;
}

export function validateRegisterForm({ name, email, password }) {
  const fieldErrors = {};

  if (typeof name !== 'string' || name.trim().length === 0) {
    fieldErrors.name = 'Name is required.';
  } else if (name.trim().length < AUTH_CONSTRAINTS.NAME_MIN_LENGTH) {
    fieldErrors.name = `Name must be at least ${AUTH_CONSTRAINTS.NAME_MIN_LENGTH} characters long.`;
  } else if (name.trim().length > AUTH_CONSTRAINTS.NAME_MAX_LENGTH) {
    fieldErrors.name = `Name must not exceed ${AUTH_CONSTRAINTS.NAME_MAX_LENGTH} characters.`;
  } else if (CONTROL_CHARS_REGEX.test(name)) {
    fieldErrors.name = 'Name contains invalid control characters.';
  }

  const emailError = validateEmailField(email);
  if (emailError) {
    fieldErrors.email = emailError;
  }

  if (typeof password !== 'string' || password.length === 0) {
    fieldErrors.password = 'Password is required.';
  } else if (password.trim().length === 0) {
    fieldErrors.password = 'Password cannot be empty or whitespace only.';
  } else if (password.includes('\0')) {
    fieldErrors.password = 'Password must not contain null bytes.';
  } else if (password.length < AUTH_CONSTRAINTS.PASSWORD_MIN_LENGTH) {
    fieldErrors.password = `Password must be at least ${AUTH_CONSTRAINTS.PASSWORD_MIN_LENGTH} characters long.`;
  } else if (password.length > AUTH_CONSTRAINTS.PASSWORD_MAX_LENGTH) {
    fieldErrors.password = `Password must not exceed ${AUTH_CONSTRAINTS.PASSWORD_MAX_LENGTH} characters.`;
  } else if (utf8Encoder.encode(password).length > AUTH_CONSTRAINTS.PASSWORD_MAX_BYTES) {
    fieldErrors.password = `Password must not exceed ${AUTH_CONSTRAINTS.PASSWORD_MAX_BYTES} bytes.`;
  }

  return fieldErrors;
}

export function mapBackendValidationErrors(details) {
  if (!Array.isArray(details)) {
    return {};
  }

  const mapped = {};
  for (const item of details) {
    if (item && typeof item.field === 'string' && typeof item.message === 'string') {
      if (!mapped[item.field]) {
        mapped[item.field] = item.message;
      }
    }
  }
  return mapped;
}

export function sanitizeInternalRedirectPath(locationState, fallback = ROUTES.DASHBOARD) {
  const from = locationState?.from;
  if (!from || typeof from.pathname !== 'string') {
    return fallback;
  }

  const pathname = from.pathname;
  if (!pathname.startsWith('/') || pathname.startsWith('//')) {
    return fallback;
  }

  if (pathname === ROUTES.LOGIN || pathname === ROUTES.REGISTER) {
    return fallback;
  }

  const search = typeof from.search === 'string' && from.search.startsWith('?') ? from.search : '';
  return `${pathname}${search}`;
}
