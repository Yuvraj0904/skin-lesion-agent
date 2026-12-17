import crypto from 'node:crypto';

const JWT_HEADER = Object.freeze({
  alg: 'HS256',
  typ: 'JWT',
});

const ENCODED_JWT_HEADER = Buffer.from(JSON.stringify(JWT_HEADER), 'utf8').toString('base64url');
const BASE64URL_SEGMENT_REGEX = /^[A-Za-z0-9_-]+$/;
const MIN_JWT_SECRET_LENGTH = 16;
const MAX_JWT_LENGTH = 8192;

function assertValidJwtSecret(jwtSecret) {
  if (typeof jwtSecret !== 'string' || jwtSecret.length < MIN_JWT_SECRET_LENGTH || /\s/.test(jwtSecret)) {
    throw new Error(
      `JWT secret must be a non-whitespace string of at least ${MIN_JWT_SECRET_LENGTH} characters.`,
    );
  }
}

function assertValidTimestampMs(nowMs) {
  if (typeof nowMs !== 'number' || !Number.isFinite(nowMs) || nowMs < 0) {
    throw new Error('JWT timestamp must be a valid non-negative number.');
  }
}

function decodeCanonicalBase64UrlBuffer(segment, label) {
  if (typeof segment !== 'string' || segment.length === 0 || !BASE64URL_SEGMENT_REGEX.test(segment)) {
    throw new Error(`Malformed JWT ${label} encoding.`);
  }

  const buffer = Buffer.from(segment, 'base64url');
  if (buffer.length === 0 || buffer.toString('base64url') !== segment) {
    throw new Error(`Non-canonical JWT ${label} encoding.`);
  }

  return buffer;
}

function decodeBase64UrlJson(segment, label) {
  const buffer = decodeCanonicalBase64UrlBuffer(segment, label);
  const parsed = JSON.parse(buffer.toString('utf8'));
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Malformed JWT ${label} JSON object.`);
  }

  return parsed;
}

/**
 * Sign an HS256 JWT containing the authenticated user's ID as `sub`.
 *
 * @param {{ subject: string, jwtSecret: string, expiresInMs: number, nowMs?: number }} params
 * @returns {string}
 */
export function signAuthToken({ subject, jwtSecret, expiresInMs, nowMs = Date.now() }) {
  if (typeof subject !== 'string' || subject.trim().length === 0) {
    throw new Error('JWT subject must be a non-empty string.');
  }

  assertValidJwtSecret(jwtSecret);
  assertValidTimestampMs(nowMs);

  if (typeof expiresInMs !== 'number' || !Number.isFinite(expiresInMs) || expiresInMs < 1000) {
    throw new Error('JWT expiration duration must be a finite number >= 1000 ms.');
  }

  const issuedAt = Math.floor(nowMs / 1000);
  const ttlSeconds = Math.floor(expiresInMs / 1000);
  const payload = {
    sub: subject.trim(),
    iat: issuedAt,
    exp: issuedAt + ttlSeconds,
  };

  const encodedPayload = Buffer.from(JSON.stringify(payload), 'utf8').toString('base64url');
  const signingInput = `${ENCODED_JWT_HEADER}.${encodedPayload}`;
  const signature = crypto
    .createHmac('sha256', jwtSecret)
    .update(signingInput)
    .digest('base64url');

  return `${signingInput}.${signature}`;
}

/**
 * Verify an HS256 JWT signature and standard claims (`sub`, `iat`, `exp`).
 *
 * @param {string} token
 * @param {string} jwtSecret
 * @param {{ nowMs?: number }} [options]
 * @returns {{ sub: string, iat: number, exp: number }}
 */
export function verifyAuthToken(token, jwtSecret, { nowMs = Date.now() } = {}) {
  if (typeof token !== 'string' || token.length === 0) {
    throw new Error('JWT token must be a non-empty string.');
  }

  if (token.length > MAX_JWT_LENGTH) {
    throw new Error('JWT token exceeds maximum allowed length.');
  }

  assertValidJwtSecret(jwtSecret);
  assertValidTimestampMs(nowMs);

  const parts = token.split('.');
  if (parts.length !== 3) {
    throw new Error('JWT must contain exactly three dot-separated segments.');
  }

  const [encodedHeader, encodedPayload, encodedSignature] = parts;
  const header = decodeBase64UrlJson(encodedHeader, 'header');
  const headerKeys = Object.keys(header);
  if (headerKeys.length !== 2 || header.alg !== 'HS256' || header.typ !== 'JWT') {
    throw new Error('Unsupported JWT header algorithm or type.');
  }

  const signingInput = `${encodedHeader}.${encodedPayload}`;
  const expectedSignature = crypto
    .createHmac('sha256', jwtSecret)
    .update(signingInput)
    .digest();

  const actualSignature = decodeCanonicalBase64UrlBuffer(encodedSignature, 'signature');

  if (
    expectedSignature.length !== actualSignature.length ||
    !crypto.timingSafeEqual(expectedSignature, actualSignature)
  ) {
    throw new Error('Invalid JWT signature.');
  }

  const payload = decodeBase64UrlJson(encodedPayload, 'payload');
  if (typeof payload.sub !== 'string' || payload.sub.trim().length === 0) {
    throw new Error('JWT subject claim is invalid.');
  }

  if (
    typeof payload.iat !== 'number' ||
    !Number.isInteger(payload.iat) ||
    payload.iat < 0 ||
    typeof payload.exp !== 'number' ||
    !Number.isInteger(payload.exp) ||
    payload.exp <= payload.iat
  ) {
    throw new Error('JWT temporal claims are invalid.');
  }

  const nowSeconds = Math.floor(nowMs / 1000);
  if (payload.iat > nowSeconds) {
    throw new Error('JWT issued-at time cannot be in the future.');
  }

  if (payload.nbf !== undefined) {
    if (
      typeof payload.nbf !== 'number' ||
      !Number.isInteger(payload.nbf) ||
      payload.nbf < 0 ||
      payload.nbf >= payload.exp
    ) {
      throw new Error('JWT not-before claim is invalid.');
    }

    if (payload.nbf > nowSeconds) {
      throw new Error('JWT token is not yet valid.');
    }
  }

  if (payload.exp <= nowSeconds) {
    throw new Error('JWT token has expired.');
  }

  return {
    sub: payload.sub,
    iat: payload.iat,
    exp: payload.exp,
  };
}
