import { hasDisallowedKeys } from '../middleware/sanitize.js';
import { LESION_CONSTRAINTS } from '../models/lesion.model.js';

const SAFE_ID_REGEX = /^[a-zA-Z0-9_-]{1,128}$/;
const CONTROL_CHARS_REGEX = /[\x00-\x1f\x7f]/;
const MULTILINE_CONTROL_CHARS_REGEX = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/;

const ALLOWED_CREATE_LESION_FIELDS = new Set(['name', 'description', 'notes']);
const ALLOWED_ADD_RECORD_FIELDS = new Set(['notes']);
const ALLOWED_COMPARE_FIELDS = new Set([
  'previousRecordId',
  'currentRecordId',
  'confirmSameLesion',
]);
const ALLOWED_ANALYZE_FIELDS = new Set(['previousRecordId', 'confirmSameLesion']);
const ALLOWED_REPORT_PDF_FIELDS = new Set([
  'previousRecordId',
  'comparisonId',
  'educationalExplanation',
  'recommendedNextStep',
  'completionStatus',
  'analysisTimestamp',
  'warnings',
  'limitations',
  'missingInformation',
]);
export const ALLOWED_ARTIFACT_NAMES = new Set([
  'previous',
  'current',
  'aligned',
  'overlay',
  'difference',
  'composite',
]);

function makeError(location, field, message) {
  return { location, field, message };
}

function validateEnvelope(body, req, allowedFields) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    return {
      isObject: false,
      errors: [makeError('body', 'body', 'Request body must be an object.')],
    };
  }
  const errors = [];
  if (req?.bodyHadDisallowedKeys || hasDisallowedKeys(body)) {
    errors.push(
      makeError('body', 'body', 'Request body contains prohibited operator or prototype keys.'),
    );
  }
  for (const field of Object.keys(body)) {
    if (!allowedFields.has(field)) {
      errors.push(makeError('body', field, `Unexpected request property "${field}".`));
    }
  }
  return { isObject: true, errors };
}

export function validateLesionIdParam(params) {
  const errors = [];
  if (!params || typeof params.lesionId !== 'string' || !SAFE_ID_REGEX.test(params.lesionId)) {
    errors.push(makeError('params', 'lesionId', 'Invalid lesion identifier.'));
  }
  return errors;
}

export function validateLesionAndRecordParams(params) {
  const errors = validateLesionIdParam(params);
  if (!params || typeof params.recordId !== 'string' || !SAFE_ID_REGEX.test(params.recordId)) {
    errors.push(makeError('params', 'recordId', 'Invalid record identifier.'));
  }
  return errors;
}

export function validateLesionAndCurrentRecordParams(params) {
  const errors = validateLesionIdParam(params);
  if (
    !params ||
    typeof params.currentRecordId !== 'string' ||
    !SAFE_ID_REGEX.test(params.currentRecordId)
  ) {
    errors.push(makeError('params', 'currentRecordId', 'Invalid current record identifier.'));
  }
  return errors;
}

export function validateLesionAndComparisonParams(params) {
  const errors = validateLesionIdParam(params);
  if (
    !params ||
    typeof params.comparisonId !== 'string' ||
    !SAFE_ID_REGEX.test(params.comparisonId)
  ) {
    errors.push(makeError('params', 'comparisonId', 'Invalid comparison identifier.'));
  }
  return errors;
}

export function validateComparisonArtifactParams(params) {
  const errors = validateLesionAndComparisonParams(params);
  if (
    !params ||
    typeof params.artifactName !== 'string' ||
    !ALLOWED_ARTIFACT_NAMES.has(params.artifactName)
  ) {
    errors.push(makeError('params', 'artifactName', 'Invalid comparison artifact name.'));
  }
  return errors;
}

export function validateCreateLesionBody(body, req) {
  const { isObject, errors } = validateEnvelope(body, req, ALLOWED_CREATE_LESION_FIELDS);
  if (!isObject) return errors;

  if (typeof body.name !== 'string' || body.name.trim().length < LESION_CONSTRAINTS.NAME_MIN_LENGTH) {
    errors.push(makeError('body', 'name', 'Lesion name is required.'));
  } else if (body.name.trim().length > LESION_CONSTRAINTS.NAME_MAX_LENGTH) {
    errors.push(
      makeError(
        'body',
        'name',
        `Lesion name must not exceed ${LESION_CONSTRAINTS.NAME_MAX_LENGTH} characters.`,
      ),
    );
  } else if (CONTROL_CHARS_REGEX.test(body.name)) {
    errors.push(makeError('body', 'name', 'Lesion name must not contain control characters.'));
  }

  if (body.description !== undefined) {
    if (typeof body.description !== 'string') {
      errors.push(makeError('body', 'description', 'Description must be a string.'));
    } else if (body.description.length > LESION_CONSTRAINTS.DESCRIPTION_MAX_LENGTH) {
      errors.push(
        makeError(
          'body',
          'description',
          `Description must not exceed ${LESION_CONSTRAINTS.DESCRIPTION_MAX_LENGTH} characters.`,
        ),
      );
    } else if (MULTILINE_CONTROL_CHARS_REGEX.test(body.description)) {
      errors.push(
        makeError('body', 'description', 'Description contains invalid control characters.'),
      );
    }
  }

  if (body.notes !== undefined) {
    if (typeof body.notes !== 'string') {
      errors.push(makeError('body', 'notes', 'Notes must be a string.'));
    } else if (body.notes.length > LESION_CONSTRAINTS.NOTES_MAX_LENGTH) {
      errors.push(
        makeError(
          'body',
          'notes',
          `Notes must not exceed ${LESION_CONSTRAINTS.NOTES_MAX_LENGTH} characters.`,
        ),
      );
    } else if (MULTILINE_CONTROL_CHARS_REGEX.test(body.notes)) {
      errors.push(makeError('body', 'notes', 'Notes contain invalid control characters.'));
    }
  }

  return errors;
}

export function validateAddRecordBody(body, req) {
  if (body === undefined) {
    return [];
  }
  const { isObject, errors } = validateEnvelope(body, req, ALLOWED_ADD_RECORD_FIELDS);
  if (!isObject) return errors;

  if (body.notes !== undefined) {
    if (typeof body.notes !== 'string') {
      errors.push(makeError('body', 'notes', 'Notes must be a string.'));
    } else if (body.notes.length > LESION_CONSTRAINTS.NOTES_MAX_LENGTH) {
      errors.push(
        makeError(
          'body',
          'notes',
          `Notes must not exceed ${LESION_CONSTRAINTS.NOTES_MAX_LENGTH} characters.`,
        ),
      );
    } else if (MULTILINE_CONTROL_CHARS_REGEX.test(body.notes)) {
      errors.push(makeError('body', 'notes', 'Notes contain invalid control characters.'));
    }
  }
  return errors;
}

export function validateComparisonRequestBody(body, req) {
  const { isObject, errors } = validateEnvelope(body, req, ALLOWED_COMPARE_FIELDS);
  if (!isObject) return errors;

  if (
    typeof body.previousRecordId !== 'string' ||
    !SAFE_ID_REGEX.test(body.previousRecordId.trim())
  ) {
    errors.push(
      makeError('body', 'previousRecordId', 'A valid previousRecordId is required.'),
    );
  }
  if (
    typeof body.currentRecordId !== 'string' ||
    !SAFE_ID_REGEX.test(body.currentRecordId.trim())
  ) {
    errors.push(makeError('body', 'currentRecordId', 'A valid currentRecordId is required.'));
  }
  if (
    typeof body.previousRecordId === 'string' &&
    typeof body.currentRecordId === 'string' &&
    body.previousRecordId.trim() === body.currentRecordId.trim()
  ) {
    errors.push(
      makeError(
        'body',
        'currentRecordId',
        'Comparison requires two distinct historical image records.',
      ),
    );
  }
  if (typeof body.confirmSameLesion !== 'boolean') {
    errors.push(
      makeError(
        'body',
        'confirmSameLesion',
        'confirmSameLesion must be explicitly set as a boolean.',
      ),
    );
  }

  return errors;
}

export function validateAnalyzeRequestBody(body, req) {
  const { isObject, errors } = validateEnvelope(body, req, ALLOWED_ANALYZE_FIELDS);
  if (!isObject) return errors;

  const trimmedPrev =
    typeof body.previousRecordId === 'string' ? body.previousRecordId.trim() : '';
  if (!trimmedPrev || !SAFE_ID_REGEX.test(trimmedPrev)) {
    errors.push(
      makeError('body', 'previousRecordId', 'A valid previousRecordId is required.'),
    );
  }

  const currentRecordId =
    typeof req?.params?.currentRecordId === 'string' ? req.params.currentRecordId.trim() : '';
  if (trimmedPrev && currentRecordId && trimmedPrev === currentRecordId) {
    errors.push(
      makeError(
        'body',
        'previousRecordId',
        'Longitudinal analysis requires two distinct historical image records.',
      ),
    );
  }

  if (typeof body.confirmSameLesion !== 'boolean') {
    errors.push(
      makeError(
        'body',
        'confirmSameLesion',
        'confirmSameLesion must be explicitly set as a boolean.',
      ),
    );
  }

  return errors;
}

export function validateReportPdfRequestBody(body, req) {
  if (body === undefined) {
    return [];
  }
  const { isObject, errors } = validateEnvelope(body, req, ALLOWED_REPORT_PDF_FIELDS);
  if (!isObject) return errors;

  for (const idField of ['previousRecordId', 'comparisonId']) {
    const val = body[idField];
    if (val !== undefined && val !== null) {
      if (typeof val !== 'string' || !SAFE_ID_REGEX.test(val.trim())) {
        errors.push(makeError('body', idField, `Invalid ${idField} identifier.`));
      }
    }
  }

  if (body.educationalExplanation !== undefined && body.educationalExplanation !== null) {
    if (typeof body.educationalExplanation !== 'string') {
      errors.push(makeError('body', 'educationalExplanation', 'educationalExplanation must be a string.'));
    } else if (body.educationalExplanation.length > 20000) {
      errors.push(makeError('body', 'educationalExplanation', 'educationalExplanation exceeds maximum length.'));
    }
  }

  if (body.recommendedNextStep !== undefined && body.recommendedNextStep !== null) {
    if (typeof body.recommendedNextStep !== 'string' || body.recommendedNextStep.length > 2000) {
      errors.push(makeError('body', 'recommendedNextStep', 'recommendedNextStep must be a string up to 2000 characters.'));
    }
  }

  for (const strField of ['completionStatus', 'analysisTimestamp']) {
    const val = body[strField];
    if (val !== undefined && val !== null) {
      if (typeof val !== 'string' || val.length > 64) {
        errors.push(makeError('body', strField, `${strField} must be a string up to 64 characters.`));
      }
    }
  }

  for (const listField of ['warnings', 'limitations', 'missingInformation']) {
    const val = body[listField];
    if (val !== undefined && val !== null) {
      if (!Array.isArray(val) || val.length > 50 || val.some((item) => typeof item !== 'string' || item.length > 1000)) {
        errors.push(
          makeError(
            'body',
            listField,
            `${listField} must be an array of up to 50 strings (max 1000 chars each).`,
          ),
        );
      }
    }
  }

  return errors;
}
