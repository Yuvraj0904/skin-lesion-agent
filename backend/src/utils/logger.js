import { REDACTED_VALUE, SENSITIVE_KEY_PATTERNS } from '../constants/security.js';

const LOG_LEVEL_PRIORITY = Object.freeze({
  debug: 10,
  info: 20,
  warn: 30,
  error: 40,
});

const CONTROL_CHARS_REGEX = /[\r\n\t\x00-\x1f\x7f]/g;
const MAX_LOGGED_PATH_LENGTH = 256;

function isSensitiveKey(key) {
  const normalized = String(key).toLowerCase();
  return SENSITIVE_KEY_PATTERNS.some((pattern) => normalized.includes(pattern));
}

export function redactString(input) {
  if (typeof input !== 'string') {
    return input;
  }

  return input
    // Mask credentials embedded in MongoDB and HTTP(S) URIs
    .replace(/((?:mongodb(?:\+srv)?|https?):\/\/[^:\s/@]+:)([^@\s]+)(@)/gi, `$1${REDACTED_VALUE}$3`)
    // Mask Bearer and Basic authorization values
    .replace(/((?:Bearer|Basic)\s+)[A-Za-z0-9\-._~+/]+=*/gi, `$1${REDACTED_VALUE}`)
    // Mask JWT-like three-part tokens
    .replace(/\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b/g, REDACTED_VALUE)
    // Mask Google API keys
    .replace(/\bAIza[0-9A-Za-z\-_]{20,}\b/g, REDACTED_VALUE)
    // Mask key=value / key:value secret pairs in strings
    .replace(
      /((?:password|passwd|secret|token|api_key|apikey|authorization|cookie|set-cookie)\s*[=:]\s*)([^\s,;]+)/gi,
      `$1${REDACTED_VALUE}`,
    );
}

/**
 * Strip query strings, fragments, and control characters before logging or echoing a request path.
 */
export function sanitizeRequestPath(rawUrl) {
  if (typeof rawUrl !== 'string' || rawUrl.length === 0) {
    return '/';
  }

  const withoutQueryOrFragment = rawUrl.split(/[?#]/, 1)[0];
  const withoutControlChars = withoutQueryOrFragment.replace(CONTROL_CHARS_REGEX, '');
  const redacted = redactString(withoutControlChars);

  if (redacted.length > MAX_LOGGED_PATH_LENGTH) {
    return `${redacted.slice(0, MAX_LOGGED_PATH_LENGTH)}...`;
  }
  return redacted || '/';
}

export function redactSensitiveData(value, seen = new WeakSet()) {
  if (value === null || value === undefined) {
    return value;
  }

  if (typeof value === 'string') {
    return redactString(value);
  }

  if (typeof value === 'bigint') {
    return value.toString();
  }

  if (typeof value !== 'object') {
    return value;
  }

  if (seen.has(value)) {
    return '[Circular]';
  }
  seen.add(value);

  if (value instanceof Error) {
    // Only extract minimal non-sensitive error metadata; never serialize stack or Axios/DB config objects
    return {
      name: value.name,
      message: redactString(value.message),
      code: value.code,
    };
  }

  if (Array.isArray(value)) {
    return value.map((item) => redactSensitiveData(item, seen));
  }

  const sanitized = {};
  for (const [key, entry] of Object.entries(value)) {
    if (isSensitiveKey(key)) {
      sanitized[key] = REDACTED_VALUE;
    } else {
      sanitized[key] = redactSensitiveData(entry, seen);
    }
  }
  return sanitized;
}

function safeSerialize(payload) {
  return JSON.stringify(payload, (_key, val) => (typeof val === 'bigint' ? val.toString() : val));
}

export function createLogger({ service = 'backend', level = 'info' } = {}) {
  const minPriority = LOG_LEVEL_PRIORITY[level] ?? LOG_LEVEL_PRIORITY.info;

  function log(logLevel, message, meta = undefined) {
    const priority = LOG_LEVEL_PRIORITY[logLevel] ?? LOG_LEVEL_PRIORITY.info;
    if (priority < minPriority) {
      return;
    }

    const payload = {
      timestamp: new Date().toISOString(),
      level: logLevel,
      service,
      message: redactString(message),
    };

    if (meta !== undefined) {
      payload.meta = redactSensitiveData(meta);
    }

    const serialized = safeSerialize(payload);
    if (logLevel === 'error') {
      console.error(serialized);
    } else if (logLevel === 'warn') {
      console.warn(serialized);
    } else {
      console.log(serialized);
    }
  }

  return {
    debug: (message, meta) => log('debug', message, meta),
    info: (message, meta) => log('info', message, meta),
    warn: (message, meta) => log('warn', message, meta),
    error: (message, meta) => log('error', message, meta),
  };
}
