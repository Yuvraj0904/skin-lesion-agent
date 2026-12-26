import net from 'node:net';
import path from 'node:path';
import dotenv from 'dotenv';

const VALID_NODE_ENVS = new Set(['development', 'test', 'production']);
const VALID_SAME_SITE = new Set(['strict', 'lax', 'none']);
const VALID_LOG_LEVELS = new Set(['debug', 'info', 'warn', 'error']);
const INSECURE_PLACEHOLDER_SECRETS = new Set([
  'replace_with_a_cryptographically_random_secret_at_least_32_chars',
  'secret',
  'changeme',
  'jwt_secret',
  'test_secret_key_that_is_secure_enough',
]);

export class ConfigurationError extends Error {
  constructor(message) {
    super(message);
    this.name = 'ConfigurationError';
  }
}

function parseInteger(value, fieldName, { min = 1, max = Number.MAX_SAFE_INTEGER } = {}) {
  const trimmed = String(value).trim();
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isInteger(parsed) || String(parsed) !== trimmed || parsed < min || parsed > max) {
    throw new ConfigurationError(`${fieldName} must be an integer between ${min} and ${max}.`);
  }
  return parsed;
}

function parseBoolean(value, defaultValue, fieldName) {
  if (value === undefined || value === '') {
    return defaultValue;
  }
  const normalized = String(value).trim().toLowerCase();
  if (normalized === 'true') return true;
  if (normalized === 'false') return false;
  throw new ConfigurationError(`${fieldName} must be "true" or "false".`);
}

function validateStrictOrigin(rawValue, fieldName) {
  const value = String(rawValue).trim();
  let parsed;
  try {
    parsed = new URL(value);
  } catch {
    throw new ConfigurationError(`${fieldName} contains an invalid origin URL.`);
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ConfigurationError(`${fieldName} origin must use http:// or https:// protocol.`);
  }
  if (parsed.username || parsed.password) {
    throw new ConfigurationError(`${fieldName} origin must not contain embedded credentials.`);
  }
  if (parsed.search || value.includes('?')) {
    throw new ConfigurationError(`${fieldName} origin must not contain a query string.`);
  }
  if (parsed.hash || value.includes('#')) {
    throw new ConfigurationError(`${fieldName} origin must not contain a URL fragment.`);
  }
  if (parsed.pathname !== '/' || value.endsWith('/')) {
    throw new ConfigurationError(`${fieldName} origin must not contain a path or trailing slash.`);
  }

  return parsed.origin;
}

function validateServiceBaseUrl(rawValue, fieldName) {
  const value = String(rawValue).trim();
  let parsed;
  try {
    parsed = new URL(value);
  } catch {
    throw new ConfigurationError(`${fieldName} must be a valid HTTP or HTTPS URL.`);
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new ConfigurationError(`${fieldName} must use http:// or https:// protocol.`);
  }
  if (parsed.username || parsed.password) {
    throw new ConfigurationError(`${fieldName} must not contain embedded credentials.`);
  }
  if (parsed.search || value.includes('?')) {
    throw new ConfigurationError(`${fieldName} must not contain a query string.`);
  }
  if (parsed.hash || value.includes('#')) {
    throw new ConfigurationError(`${fieldName} must not contain a URL fragment.`);
  }

  return value.replace(/\/+$/, '');
}

function parseCorsOrigins(rawFrontendUrl) {
  const origins = rawFrontendUrl
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);

  if (origins.length === 0) {
    throw new ConfigurationError('FRONTEND_URL must define at least one allowed origin.');
  }

  return origins.map((origin) => validateStrictOrigin(origin, 'FRONTEND_URL'));
}

function parsePort(portStr) {
  if (!/^[1-9]\d{0,4}$/.test(portStr)) {
    return null;
  }
  const portNum = Number.parseInt(portStr, 10);
  return portNum >= 1 && portNum <= 65535 ? portNum : null;
}

function isValidDnsHostname(hostname) {
  if (!hostname || hostname.length > 253) {
    return false;
  }
  if (hostname.startsWith('.') || hostname.endsWith('.') || hostname.includes('..')) {
    return false;
  }

  const labels = hostname.split('.');
  const labelPattern = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$/;
  if (!labels.every((label) => labelPattern.test(label))) {
    return false;
  }

  // Reject dotted all-numeric strings (e.g. malformed IPv4 like 999.1.1.1 or 1.2.3.4.5)
  const lastLabel = labels[labels.length - 1];
  return !/^\d+$/.test(lastLabel);
}

function validateHostPortSegment(segment, { allowPort, isSrv }) {
  if (!segment) {
    return false;
  }

  if (segment.startsWith('[')) {
    if (isSrv) {
      return false;
    }
    const closeBracketIndex = segment.indexOf(']');
    if (closeBracketIndex <= 1 || segment.indexOf('[', 1) !== -1) {
      return false;
    }

    const ipv6Literal = segment.slice(1, closeBracketIndex);
    if (!net.isIPv6(ipv6Literal)) {
      return false;
    }

    const remainder = segment.slice(closeBracketIndex + 1);
    if (remainder === '') {
      return true;
    }
    if (!allowPort || !remainder.startsWith(':')) {
      return false;
    }
    return parsePort(remainder.slice(1)) !== null;
  }

  if (segment.includes('[') || segment.includes(']')) {
    return false;
  }

  const colonIndex = segment.indexOf(':');
  let hostname = segment;
  if (colonIndex !== -1) {
    if (!allowPort || segment.indexOf(':', colonIndex + 1) !== -1) {
      return false;
    }
    hostname = segment.slice(0, colonIndex);
    const portStr = segment.slice(colonIndex + 1);
    if (!hostname || parsePort(portStr) === null) {
      return false;
    }
  }

  if (/^\d+(?:\.\d+)*$/.test(hostname)) {
    return !isSrv && net.isIPv4(hostname);
  }

  return isValidDnsHostname(hostname);
}

function validateMongoDbUri(rawValue) {
  const value = String(rawValue).trim();

  if (/\s/.test(value)) {
    throw new ConfigurationError('MONGODB_URI must not contain whitespace.');
  }

  const isSrv = value.startsWith('mongodb+srv://');
  const isStandard = value.startsWith('mongodb://');
  if (!isSrv && !isStandard) {
    throw new ConfigurationError('MONGODB_URI must start with "mongodb://" or "mongodb+srv://".');
  }

  const schemeLength = isSrv ? 'mongodb+srv://'.length : 'mongodb://'.length;
  const remainder = value.slice(schemeLength);

  if (!remainder || remainder.includes('#')) {
    throw new ConfigurationError('MONGODB_URI is malformed.');
  }

  const authorityEndIndex = remainder.search(/[/?]/);
  const authority = authorityEndIndex === -1 ? remainder : remainder.slice(0, authorityEndIndex);

  if (!authority) {
    throw new ConfigurationError('MONGODB_URI must include a valid host.');
  }

  let hostsPart = authority;
  const atIndex = authority.lastIndexOf('@');
  if (atIndex !== -1) {
    if (authority.indexOf('@') !== atIndex) {
      throw new ConfigurationError('MONGODB_URI contains invalid credentials formatting.');
    }
    const userInfo = authority.slice(0, atIndex);
    hostsPart = authority.slice(atIndex + 1);

    if (!userInfo || userInfo.startsWith(':')) {
      throw new ConfigurationError('MONGODB_URI contains malformed credentials.');
    }

    const credColonIndex = userInfo.indexOf(':');
    if (credColonIndex !== -1) {
      if (userInfo.indexOf(':', credColonIndex + 1) !== -1 || userInfo.endsWith(':')) {
        throw new ConfigurationError('MONGODB_URI contains malformed credentials.');
      }
    }
  }

  if (!hostsPart) {
    throw new ConfigurationError('MONGODB_URI must include a valid host.');
  }

  const hosts = hostsPart.split(',');
  if (isSrv && hosts.length !== 1) {
    throw new ConfigurationError('mongodb+srv:// MONGODB_URI must specify a single hostname.');
  }

  for (const host of hosts) {
    if (!validateHostPortSegment(host, { allowPort: !isSrv, isSrv })) {
      throw new ConfigurationError(
        isSrv
          ? 'MONGODB_URI contains an invalid SRV hostname or disallowed port.'
          : 'MONGODB_URI contains an invalid host or port.',
      );
    }
  }

  return value;
}

function validateJwtSecret(jwtSecret, nodeEnv) {
  if (/\s/.test(jwtSecret)) {
    return 'JWT_SECRET must not contain whitespace.';
  }

  if (nodeEnv === 'production') {
    if (jwtSecret.length < 32) {
      return 'JWT_SECRET must be at least 32 characters in production.';
    }
    if (INSECURE_PLACEHOLDER_SECRETS.has(jwtSecret.toLowerCase())) {
      return 'JWT_SECRET must not use a placeholder or sample value in production.';
    }
    if (new Set(jwtSecret).size < 10) {
      return 'JWT_SECRET does not have sufficient character diversity for production.';
    }
    return null;
  }

  if (jwtSecret.length < 16) {
    return 'JWT_SECRET must be at least 16 characters.';
  }
  return null;
}

export function loadEnv(rawEnv = process.env, { loadDotenv = false } = {}) {
  if (loadDotenv) {
    dotenv.config();
  }

  const errors = [];
  const requiredFields = ['NODE_ENV', 'PORT', 'MONGODB_URI', 'JWT_SECRET', 'FRONTEND_URL', 'AGENT_SERVICE_URL'];

  for (const key of requiredFields) {
    if (!rawEnv[key] || String(rawEnv[key]).trim() === '') {
      errors.push(`Missing mandatory environment variable: ${key}`);
    }
  }

  if (errors.length > 0) {
    throw new ConfigurationError(errors.join(' | '));
  }

  const nodeEnv = String(rawEnv.NODE_ENV).trim();
  if (!VALID_NODE_ENVS.has(nodeEnv)) {
    errors.push(`NODE_ENV must be one of: ${Array.from(VALID_NODE_ENVS).join(', ')}.`);
  }

  let port;
  try {
    port = parseInteger(rawEnv.PORT, 'PORT', { min: 1, max: 65535 });
  } catch (err) {
    errors.push(err.message);
  }

  let mongodbUri;
  try {
    mongodbUri = validateMongoDbUri(rawEnv.MONGODB_URI);
  } catch (err) {
    errors.push(err.message);
  }

  const jwtSecret = String(rawEnv.JWT_SECRET).trim();
  const jwtError = validateJwtSecret(jwtSecret, nodeEnv);
  if (jwtError) {
    errors.push(jwtError);
  }

  let corsAllowedOrigins = [];
  try {
    corsAllowedOrigins = parseCorsOrigins(String(rawEnv.FRONTEND_URL));
  } catch (err) {
    errors.push(err.message);
  }

  let agentServiceUrl;
  try {
    agentServiceUrl = validateServiceBaseUrl(String(rawEnv.AGENT_SERVICE_URL), 'AGENT_SERVICE_URL');
  } catch (err) {
    errors.push(err.message);
  }

  const cookieSameSite = String(rawEnv.COOKIE_SAME_SITE || 'lax').trim().toLowerCase();
  if (!VALID_SAME_SITE.has(cookieSameSite)) {
    errors.push(`COOKIE_SAME_SITE must be one of: ${Array.from(VALID_SAME_SITE).join(', ')}.`);
  }

  let cookieSecure;
  try {
    cookieSecure = parseBoolean(rawEnv.COOKIE_SECURE, nodeEnv === 'production', 'COOKIE_SECURE');
  } catch (err) {
    errors.push(err.message);
  }

  if (nodeEnv === 'production' && cookieSecure === false) {
    errors.push('COOKIE_SECURE must be true in production.');
  }

  if (cookieSameSite === 'none' && !cookieSecure) {
    errors.push('COOKIE_SECURE must be true when COOKIE_SAME_SITE is "none".');
  }

  let cookieMaxAgeMs;
  try {
    cookieMaxAgeMs = parseInteger(rawEnv.COOKIE_MAX_AGE_MS || '86400000', 'COOKIE_MAX_AGE_MS', { min: 60000 });
  } catch (err) {
    errors.push(err.message);
  }

  let rateLimitWindowMs;
  let rateLimitMaxRequests;
  let authRateLimitMaxRequests;
  let analysisRateLimitMaxRequests;
  let trustProxy;
  try {
    rateLimitWindowMs = parseInteger(rawEnv.RATE_LIMIT_WINDOW_MS || '900000', 'RATE_LIMIT_WINDOW_MS', { min: 1000 });
    rateLimitMaxRequests = parseInteger(rawEnv.RATE_LIMIT_MAX_REQUESTS || '100', 'RATE_LIMIT_MAX_REQUESTS', { min: 1 });
    authRateLimitMaxRequests = parseInteger(
      rawEnv.AUTH_RATE_LIMIT_MAX_REQUESTS || '10',
      'AUTH_RATE_LIMIT_MAX_REQUESTS',
      { min: 1 },
    );
    analysisRateLimitMaxRequests = parseInteger(
      rawEnv.ANALYSIS_RATE_LIMIT_MAX_REQUESTS || '10',
      'ANALYSIS_RATE_LIMIT_MAX_REQUESTS',
      { min: 1, max: 1000 },
    );
    trustProxy = parseInteger(rawEnv.TRUST_PROXY || '0', 'TRUST_PROXY', { min: 0, max: 10 });
  } catch (err) {
    errors.push(err.message);
  }

  const logLevel = String(rawEnv.LOG_LEVEL || 'info').trim().toLowerCase();
  if (!VALID_LOG_LEVELS.has(logLevel)) {
    errors.push(`LOG_LEVEL must be one of: ${Array.from(VALID_LOG_LEVELS).join(', ')}.`);
  }

  let agentServiceTimeoutMs;
  let agentAnalysisTimeoutMs;
  let maxUploadSizeMb;
  try {
    agentServiceTimeoutMs = parseInteger(
      rawEnv.AGENT_SERVICE_TIMEOUT_MS || '30000',
      'AGENT_SERVICE_TIMEOUT_MS',
      { min: 1000, max: 120000 },
    );
    agentAnalysisTimeoutMs = parseInteger(
      rawEnv.AGENT_ANALYSIS_TIMEOUT_MS || '105000',
      'AGENT_ANALYSIS_TIMEOUT_MS',
      { min: 5000, max: 180000 },
    );
    maxUploadSizeMb = parseInteger(rawEnv.MAX_UPLOAD_SIZE_MB || '10', 'MAX_UPLOAD_SIZE_MB', {
      min: 1,
      max: 50,
    });
  } catch (err) {
    errors.push(err.message);
  }

  const storageLocalDir = path.resolve(
    String(rawEnv.STORAGE_LOCAL_DIR || './storage').trim() || './storage',
  );
  const internalServiceToken = String(rawEnv.INTERNAL_SERVICE_TOKEN || '').trim();

  if (errors.length > 0) {
    throw new ConfigurationError(`Backend environment validation failed: ${errors.join(' | ')}`);
  }

  return Object.freeze({
    nodeEnv,
    isProduction: nodeEnv === 'production',
    isDevelopment: nodeEnv === 'development',
    isTest: nodeEnv === 'test',
    port,
    mongodbUri,
    jwtSecret,
    corsAllowedOrigins: Object.freeze(corsAllowedOrigins),
    agentServiceUrl,
    agentServiceTimeoutMs,
    agentAnalysisTimeoutMs,
    internalServiceToken,
    storageLocalDir,
    maxUploadSizeMb,
    maxUploadBytes: maxUploadSizeMb * 1024 * 1024,
    trustProxy,
    logLevel,
    cookie: Object.freeze({
      secure: cookieSecure,
      sameSite: cookieSameSite,
      maxAgeMs: cookieMaxAgeMs,
    }),
    rateLimit: Object.freeze({
      windowMs: rateLimitWindowMs,
      maxRequests: rateLimitMaxRequests,
      authMaxRequests: authRateLimitMaxRequests,
      analysisMaxRequests: analysisRateLimitMaxRequests,
    }),
  });
}
