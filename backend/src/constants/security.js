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

export function buildAuthCookieOptions(env) {
  return Object.freeze({
    httpOnly: true,
    secure: env.isProduction ? true : env.cookie.secure,
    sameSite: env.cookie.sameSite,
    maxAge: env.cookie.maxAgeMs,
    path: '/',
  });
}
