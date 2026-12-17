const PROHIBITED_PROTOTYPE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Recursively strips prototype-pollution keys and MongoDB operator/dot-notation keys
 * from object property names while preserving all legitimate primitive values (including
 * dotted strings such as email addresses, filenames, and decimal measurements).
 *
 * Defense-in-depth note: Generic input sanitization alone does NOT prevent NoSQL injection.
 * Route handlers and services must still enforce strict schema/DTO validation, allowlisted
 * query parameters, and explicit MongoDB/Mongoose query construction.
 */
export function sanitizeValue(value) {
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeValue(item));
  }

  if (value !== null && typeof value === 'object') {
    const cleanObject = {};
    for (const key of Object.keys(value)) {
      if (PROHIBITED_PROTOTYPE_KEYS.has(key)) {
        continue;
      }
      if (key.startsWith('$') || key.includes('.')) {
        continue;
      }
      cleanObject[key] = sanitizeValue(value[key]);
    }
    return cleanObject;
  }

  return value;
}

export function hasDisallowedKeys(value) {
  if (Array.isArray(value)) {
    return value.some((item) => hasDisallowedKeys(item));
  }

  if (value !== null && typeof value === 'object') {
    for (const key of Object.keys(value)) {
      if (PROHIBITED_PROTOTYPE_KEYS.has(key) || key.startsWith('$') || key.includes('.')) {
        return true;
      }
      if (hasDisallowedKeys(value[key])) {
        return true;
      }
    }
  }

  return false;
}

export function sanitizeRequest(req, _res, next) {
  if (req.body && typeof req.body === 'object') {
    req.bodyHadDisallowedKeys = hasDisallowedKeys(req.body);
    req.body = sanitizeValue(req.body);
  }

  if (req.params && typeof req.params === 'object') {
    req.params = sanitizeValue(req.params);
  }

  // Never mutate req.query in-place (Express query objects may be read-only getters and
  // query parameters should be enforced via strict allowlist validation).
  if (req.query && typeof req.query === 'object') {
    req.sanitizedQuery = Object.freeze(sanitizeValue(req.query));
  }

  next();
}
