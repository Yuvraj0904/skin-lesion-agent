export const REQUEST_BODY_LIMITS = Object.freeze({
  JSON_LIMIT: '100kb',
  URLENCODED_LIMIT: '100kb',
});

export const SENSITIVE_KEY_PATTERNS = Object.freeze([
  'password',
  'passwd',
  'passphrase',
  'secret',
  'token',
  'jwt',
  'authorization',
  'cookie',
  'set-cookie',
  'x-api-key',
  'apikey',
  'api_key',
  'credential',
  'mongodb_uri',
  'mongodburi',
  'connectionstring',
  'privatekey',
  'private_key',
  'session',
]);

export const REDACTED_VALUE = '[REDACTED]';

export const AUTH_COOKIE_NAME = 'auth_token';

const VALID_AUTH_COOKIE_SAME_SITE = new Set(['strict', 'lax', 'none']);

export function buildAuthCookieOptions(env) {
  if (!env || typeof env !== 'object' || !env.cookie || typeof env.cookie !== 'object') {
    throw new Error('Cookie configuration is missing.');
  }

  const sameSite = String(env.cookie.sameSite || '').trim().toLowerCase();
  if (!VALID_AUTH_COOKIE_SAME_SITE.has(sameSite)) {
    throw new Error('Cookie sameSite configuration is invalid.');
  }

  if (typeof env.cookie.secure !== 'boolean') {
    throw new Error('Cookie secure configuration must be a boolean.');
  }

  if (
    typeof env.cookie.maxAgeMs !== 'number' ||
    !Number.isInteger(env.cookie.maxAgeMs) ||
    env.cookie.maxAgeMs < 60000
  ) {
    throw new Error('Cookie maxAgeMs configuration is invalid.');
  }

  const secure = Boolean(env.isProduction) || env.cookie.secure;
  if (sameSite === 'none' && !secure) {
    throw new Error('Cookie secure must be true when sameSite is "none".');
  }

  return Object.freeze({
    httpOnly: true,
    secure,
    sameSite,
    maxAge: env.cookie.maxAgeMs,
    path: '/',
  });
}
