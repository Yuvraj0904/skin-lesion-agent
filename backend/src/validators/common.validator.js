import { hasDisallowedKeys } from '../middleware/sanitize.js';

export function rejectUnexpectedQueryParams(allowedKeys = []) {
  const allowedSet = new Set(allowedKeys);

  return function validateQuery(query) {
    if (!query || typeof query !== 'object') {
      return [];
    }

    const errors = [];

    if (hasDisallowedKeys(query)) {
      errors.push({
        location: 'query',
        field: 'query',
        message: 'Query contains prohibited operator or prototype keys.',
      });
    }

    for (const field of Object.keys(query)) {
      if (!allowedSet.has(field)) {
        errors.push({
          location: 'query',
          field,
          message: `Unexpected query parameter "${field}".`,
        });
        continue;
      }

      const rawValue = query[field];
      if (rawValue !== null && typeof rawValue === 'object') {
        errors.push({
          location: 'query',
          field,
          message: `Query parameter "${field}" must be a scalar value.`,
        });
      }
    }

    return errors;
  };
}
