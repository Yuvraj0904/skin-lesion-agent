import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';

export const MAX_ANALYSIS_REQUEST_LENGTH = 1000;
export const MAX_CONTEXT_JSON_BYTES = 4096;
export const MAX_HISTORY_RECORDS_COUNT = 50;
export const MAX_HISTORY_JSON_BYTES = 65536;

const DETERMINISTIC_VALIDATION_STATUSES = new Set([400, 413, 415]);
const INTERNAL_AUTH_ERROR_CODES = new Set([
  'UNAUTHORIZED',
  'UNAUTHENTICATED_USER',
  'SERVICE_AUTH_NOT_CONFIGURED',
]);
const ALLOWED_HISTORY_RECORD_KEYS = new Set([
  'user_id',
  'lesion_id',
  'record_id',
  'recorded_at',
  'summary',
  'image_sha256',
  'quality_status',
  'image_available',
]);
const SAFE_ERROR_CODE_REGEX = /^[A-Z0-9_]{1,64}$/;
const SAFE_4XX_ERROR_CODES = new Set([
  'EMPTY_FILE',
  'FILE_TOO_LARGE',
  'INVALID_FILE_TYPE',
  'UNSUPPORTED_IMAGE_FORMAT',
  'IMAGE_FORMAT_MISMATCH',
  'CORRUPTED_IMAGE',
  'IMAGE_TOO_LARGE',
  'IMAGE_DIMENSIONS_INVALID',
  'INVALID_ANALYSIS_CONTEXT',
  'INVALID_HISTORY_RECORDS',
  'INVALID_COMPARISON_METADATA',
  'SAME_LESION_CONFIRMATION_REQUIRED',
  'DUPLICATE_RECORD_SELECTION',
  'LESION_ID_MISMATCH',
  'CROSS_USER_ACCESS_DENIED',
  'HISTORY_RECORD_CONTEXT_MISMATCH',
  'INCOMPLETE_LONGITUDINAL_CONTEXT',
  'MISSING_HISTORY_RECORD',
  'INVALID_LESION_ID',
  'INVALID_RECORD_ID',
  'INVALID_AUTHENTICATED_USER_ID',
  'VALIDATION_ERROR',
  'RATE_LIMIT_EXCEEDED',
  'REPORT_SAFETY_REJECTED',
]);

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function sanitizeRemoteCode(rawCode) {
  if (typeof rawCode !== 'string') {
    return 'AGENT_SERVICE_ERROR';
  }
  const normalized = rawCode.trim().toUpperCase();
  if (SAFE_ERROR_CODE_REGEX.test(normalized) && SAFE_4XX_ERROR_CODES.has(normalized)) {
    return normalized;
  }
  return 'AGENT_SERVICE_ERROR';
}

function buildPublicRemoteErrorMessage(statusCode, safeCode) {
  if (statusCode === HTTP_STATUS.TOO_MANY_REQUESTS) {
    return 'The image analysis service is currently busy. Please try again later.';
  }
  if (statusCode === 504) {
    return 'The image analysis service timed out. Please try again later.';
  }
  if (statusCode >= 500) {
    return 'The image analysis service encountered an unexpected error. Please try again later.';
  }
  if (safeCode === 'HISTORY_RECORD_CONTEXT_MISMATCH' || safeCode === 'CROSS_USER_ACCESS_DENIED') {
    return 'Requested historical records failed authorization verification.';
  }
  if (safeCode === 'INCOMPLETE_LONGITUDINAL_CONTEXT' || safeCode === 'MISSING_HISTORY_RECORD') {
    return 'Longitudinal analysis requires complete, authorized record context.';
  }
  if (safeCode === 'SAME_LESION_CONFIRMATION_REQUIRED') {
    return 'Explicit confirmation that both records represent the same physical lesion is required.';
  }
  if (safeCode === 'INVALID_ANALYSIS_CONTEXT' || safeCode === 'INVALID_HISTORY_RECORDS') {
    return 'Analysis metadata failed validation.';
  }
  if (safeCode === 'FILE_TOO_LARGE' || safeCode === 'IMAGE_TOO_LARGE') {
    return 'Image file exceeds the maximum permitted size.';
  }
  if (safeCode === 'UNSUPPORTED_IMAGE_FORMAT' || safeCode === 'IMAGE_FORMAT_MISMATCH') {
    return 'Uploaded image format is unsupported or invalid.';
  }
  if (safeCode === 'CORRUPTED_IMAGE' || safeCode === 'EMPTY_FILE') {
    return 'Uploaded image could not be decoded safely.';
  }
  if (safeCode === 'REPORT_SAFETY_REJECTED') {
    return 'PDF report generation was blocked by medical-safety validation.';
  }
  return 'The image analysis service could not complete this request.';
}

function isDeterministicValidationError(error) {
  return error instanceof ApiError && DETERMINISTIC_VALIDATION_STATUSES.has(error.statusCode);
}

/**
 * HTTP client bridging the authenticated Node.js backend to the internal Python agent service.
 *
 * Python never accesses MongoDB directly; all user-verified metadata and image bytes cross
 * this boundary over HTTP with `X-Internal-Service-Token` and `X-Authenticated-User-Id`.
 */
export function createAgentClient({
  baseUrl,
  internalServiceToken = '',
  timeoutMs = 30000,
  analysisTimeoutMs = timeoutMs,
  maxUploadBytes = 10 * 1024 * 1024,
  fetchImpl = globalThis.fetch,
  logger,
} = {}) {
  const normalizedBaseUrl = String(baseUrl || '').replace(/\/+$/, '');

  function buildAuthHeaders(userId) {
    const headers = {};
    if (internalServiceToken) {
      headers['X-Internal-Service-Token'] = internalServiceToken;
    }
    if (userId) {
      headers['X-Authenticated-User-Id'] = String(userId);
    }
    return headers;
  }

  async function postMultipart(endpoint, formData, { userId, timeoutOverrideMs } = {}) {
    const effectiveTimeoutMs =
      typeof timeoutOverrideMs === 'number' && Number.isFinite(timeoutOverrideMs) && timeoutOverrideMs > 0
        ? timeoutOverrideMs
        : timeoutMs;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), effectiveTimeoutMs);
    timer.unref?.();

    let response;
    try {
      response = await fetchImpl(`${normalizedBaseUrl}${endpoint}`, {
        method: formData ? 'POST' : 'GET',
        redirect: 'error',
        headers: buildAuthHeaders(userId),
        body: formData,
        signal: controller.signal,
      });
    } catch (error) {
      clearTimeout(timer);
      if (error instanceof ApiError) {
        throw error;
      }
      if (error?.name === 'AbortError') {
        throw new ApiError({
          statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
          code: 'AGENT_SERVICE_TIMEOUT',
          message: 'The image analysis service timed out. Please try again later.',
        });
      }
      logger?.warn?.('Agent service request failed', { endpoint, error });
      throw new ApiError({
        statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
        code: 'AGENT_SERVICE_UNAVAILABLE',
        message: 'The image analysis service is currently unavailable.',
      });
    }

    try {
      const contentType = String(response.headers?.get?.('content-type') || '');
      let rawText = '';
      try {
        rawText = typeof response.text === 'function' ? await response.text() : '';
      } catch (readError) {
        if (readError?.name === 'AbortError') {
          throw new ApiError({
            statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
            code: 'AGENT_SERVICE_TIMEOUT',
            message: 'The image analysis service timed out. Please try again later.',
          });
        }
        logger?.warn?.('Agent service response body read failed', {
          endpoint,
          statusCode: response.status,
        });
        throw new ApiError({
          statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
          code: 'INVALID_AGENT_RESPONSE',
          message: 'The image analysis service returned an unreadable response.',
        });
      }

      let json = null;
      let parseFailed = false;
      if (rawText.trim().length > 0 && contentType.includes('application/json')) {
        try {
          json = JSON.parse(rawText);
        } catch {
          parseFailed = true;
          logger?.warn?.('Agent service returned malformed JSON', {
            endpoint,
            statusCode: response.status,
          });
        }
      }

      if (!response.ok) {
        const remoteErr = isPlainObject(json?.error) ? json.error : {};
        const rawCode = typeof remoteErr.code === 'string' ? remoteErr.code.trim().toUpperCase() : '';
        // Never relay internal service-to-service 401 auth errors as browser session expiry.
        if (response.status === HTTP_STATUS.UNAUTHORIZED || INTERNAL_AUTH_ERROR_CODES.has(rawCode)) {
          logger?.warn?.('Agent service authentication rejected', {
            endpoint,
            statusCode: response.status,
            remoteCode: rawCode || 'UNAUTHORIZED',
          });
          throw new ApiError({
            statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
            code: 'AGENT_SERVICE_AUTH_FAILED',
            message: 'The image analysis service is temporarily unavailable.',
          });
        }
        const safeStatus =
          response.status >= 400 && response.status < 600
            ? response.status
            : HTTP_STATUS.SERVICE_UNAVAILABLE;
        const safeCode = safeStatus >= 500 ? 'AGENT_SERVICE_ERROR' : sanitizeRemoteCode(rawCode);
        if (safeStatus >= 500) {
          logger?.warn?.('Agent service returned server error', {
            endpoint,
            statusCode: safeStatus,
            remoteCode: SAFE_ERROR_CODE_REGEX.test(rawCode) ? rawCode : parseFailed ? 'MALFORMED_JSON' : 'UNKNOWN',
          });
        }
        // Never forward arbitrary remote Python 5xx or untrusted messages directly to browser.
        throw new ApiError({
          statusCode: safeStatus,
          code: safeStatus === 504 ? 'AGENT_SERVICE_TIMEOUT' : safeCode,
          message: buildPublicRemoteErrorMessage(safeStatus, safeCode),
        });
      }

      if (parseFailed || rawText.trim().length === 0 || !contentType.includes('application/json') || !isPlainObject(json)) {
        logger?.warn?.('Agent service returned invalid success response envelope', {
          endpoint,
          statusCode: response.status,
          parseFailed,
        });
        throw new ApiError({
          statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
          code: 'INVALID_AGENT_RESPONSE',
          message: 'The image analysis service returned an invalid response.',
        });
      }

      if (endpoint.startsWith('/api/v1/ml/') && json.success !== true) {
        throw new ApiError({ statusCode: 503, code: 'INVALID_AGENT_RESPONSE', message: 'Model unavailable.' });
      }
      return json.data ?? null;
    } finally {
      clearTimeout(timer);
    }
  }

  return {
    modelStatus({ userId }) {
      return postMultipart('/api/v1/ml/status', undefined, { userId });
    },
    predictImage({ userId, buffer, mimeType }) {
      const ext = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp' }[mimeType];
      const form = new FormData();
      form.append('file', new Blob([buffer], { type: mimeType }), `record.${ext}`);
      return postMultipart('/api/v1/ml/predict', form, { userId });
    },
    /**
     * Validate and assess an uploaded image via Phase 3 Python endpoints.
     *
     * Deterministic validation failures (400/413/415 — e.g. corrupted image, invalid dimensions,
     * pixel bomb, format mismatch) are RE-THROWN so invalid bytes are never persisted.
     * Infrastructure failures (5xx, timeout, network outage) degrade gracefully with explicit
     * `imageValidationStatus: 'unvalidated_service_unavailable'`.
     */
    async assessUploadedImage({ buffer, filename, mimeType }) {
      const warnings = [];
      let imageQuality = null;
      let analysisResults = null;
      let imageValidationStatus = 'validated';

      try {
        const qualityForm = new FormData();
        qualityForm.append('file', new Blob([buffer], { type: mimeType }), filename);
        imageQuality = await postMultipart('/api/v1/images/quality', qualityForm);
      } catch (err) {
        if (isDeterministicValidationError(err)) {
          throw err;
        }
        imageValidationStatus = 'unvalidated_service_unavailable';
        warnings.push(
          `Image validation and quality assessment were unavailable during upload (${err.code || 'UNAVAILABLE'}). Image has not been fully decoded or validated.`,
        );
      }

      if (imageQuality && imageQuality.overall_status !== 'poor') {
        try {
          const featuresForm = new FormData();
          featuresForm.append('file', new Blob([buffer], { type: mimeType }), filename);
          analysisResults = await postMultipart('/api/v1/images/features', featuresForm);
        } catch (err) {
          if (isDeterministicValidationError(err)) {
            throw err;
          }
          warnings.push(
            `Visual feature analysis was unavailable during upload (${err.code || 'UNAVAILABLE'}).`,
          );
        }
      } else if (imageQuality?.overall_status === 'poor') {
        warnings.push(
          'Downstream visual feature analysis was skipped because image quality was assessed as poor.',
        );
      }

      return { imageQuality, analysisResults, warnings, imageValidationStatus };
    },

    /**
     * Execute verified longitudinal comparison via Python OpenCV comparison endpoint.
     */
    async compareLesionImages({
      userId,
      lesionId,
      comparisonId,
      previousRecord,
      previousBuffer,
      currentRecord,
      currentBuffer,
      userConfirmedSameLesion,
    }) {
      const formData = new FormData();
      formData.append(
        'previous_file',
        new Blob([previousBuffer], { type: previousRecord.imageReference.mimeType }),
        previousRecord.imageReference.originalFilename || 'previous.png',
      );
      formData.append(
        'current_file',
        new Blob([currentBuffer], { type: currentRecord.imageReference.mimeType }),
        currentRecord.imageReference.originalFilename || 'current.png',
      );
      formData.append(
        'metadata',
        JSON.stringify({
          comparison_id: comparisonId,
          lesion_id: lesionId,
          previous_record_id: previousRecord.recordId,
          current_record_id: currentRecord.recordId,
          previous_lesion_id: previousRecord.lesionId,
          current_lesion_id: currentRecord.lesionId,
          previous_user_id: String(previousRecord.userId),
          current_user_id: String(currentRecord.userId),
          previous_timestamp: previousRecord.uploadTimestamp
            ? new Date(previousRecord.uploadTimestamp).toISOString()
            : null,
          current_timestamp: currentRecord.uploadTimestamp
            ? new Date(currentRecord.uploadTimestamp).toISOString()
            : null,
          user_confirmed_same_lesion: userConfirmedSameLesion === true,
        }),
      );
      formData.append('include_artifacts', 'true');

      return postMultipart('/api/v1/comparisons/compare', formData, { userId });
    },

    /**
     * Invoke live LangGraph agent endpoint (`POST /agent/analyze`) with backend-authorized
     * historical metadata and optional previous-record image bytes.
     */
    async analyzeWithAgent({
      userId,
      fileBuffer,
      filename,
      mimeType,
      analysisRequest = '',
      context = {},
      previousFile = null,
      historyRecords = null,
    }) {
      if (!Buffer.isBuffer(fileBuffer) || fileBuffer.length === 0) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'IMAGE_REQUIRED',
          message: 'A valid current image buffer is required for analysis.',
        });
      }
      if (fileBuffer.length > maxUploadBytes) {
        throw new ApiError({
          statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
          code: 'FILE_TOO_LARGE',
          message: 'Current image exceeds the maximum permitted upload size.',
        });
      }

      const formData = new FormData();
      formData.append('file', new Blob([fileBuffer], { type: mimeType }), filename || 'current.png');

      if (analysisRequest !== undefined && analysisRequest !== null) {
        if (typeof analysisRequest !== 'string') {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_ANALYSIS_REQUEST',
            message: 'Analysis request must be a string.',
          });
        }
        const normalizedRequest = analysisRequest.trim();
        if (normalizedRequest.length > MAX_ANALYSIS_REQUEST_LENGTH) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_ANALYSIS_REQUEST',
            message: `Analysis request exceeds maximum permitted length (${MAX_ANALYSIS_REQUEST_LENGTH} characters).`,
          });
        }
        if (normalizedRequest) {
          formData.append('analysis_request', normalizedRequest);
        }
      }

      if (context !== undefined && context !== null) {
        if (!isPlainObject(context)) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_ANALYSIS_CONTEXT',
            message: 'Analysis context must be a JSON object.',
          });
        }
        const serializedContext = JSON.stringify(context);
        if (Buffer.byteLength(serializedContext, 'utf8') > MAX_CONTEXT_JSON_BYTES) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_ANALYSIS_CONTEXT',
            message: `Analysis context exceeds maximum permitted size (${MAX_CONTEXT_JSON_BYTES} bytes).`,
          });
        }
        formData.append('context', serializedContext);
      }

      if (previousFile !== null && previousFile !== undefined) {
        if (!Buffer.isBuffer(previousFile.buffer) || previousFile.buffer.length === 0) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'IMAGE_REQUIRED',
            message: 'A valid previous image buffer is required for longitudinal analysis.',
          });
        }
        if (previousFile.buffer.length > maxUploadBytes) {
          throw new ApiError({
            statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
            code: 'FILE_TOO_LARGE',
            message: 'Previous image exceeds the maximum permitted upload size.',
          });
        }
        formData.append(
          'previous_file',
          new Blob([previousFile.buffer], { type: previousFile.mimeType }),
          previousFile.filename || 'previous.png',
        );
      }

      if (historyRecords !== null && historyRecords !== undefined) {
        if (!Array.isArray(historyRecords)) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_HISTORY_RECORDS',
            message: 'Authorized history records must be an array.',
          });
        }
        if (historyRecords.length > MAX_HISTORY_RECORDS_COUNT) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_HISTORY_RECORDS',
            message: `Authorized history records exceed maximum permitted count (${MAX_HISTORY_RECORDS_COUNT}).`,
          });
        }
        for (const item of historyRecords) {
          if (!isPlainObject(item)) {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Each authorized history record must be a plain object.',
            });
          }
          for (const key of Object.keys(item)) {
            if (!ALLOWED_HISTORY_RECORD_KEYS.has(key)) {
              throw new ApiError({
                statusCode: HTTP_STATUS.BAD_REQUEST,
                code: 'INVALID_HISTORY_RECORDS',
                message: `Unexpected field "${key}" in authorized history record.`,
              });
            }
          }
          if (
            typeof item.user_id !== 'string' ||
            !item.user_id.trim() ||
            typeof item.lesion_id !== 'string' ||
            !item.lesion_id.trim() ||
            typeof item.record_id !== 'string' ||
            !item.record_id.trim() ||
            typeof item.recorded_at !== 'string' ||
            !item.recorded_at.trim()
          ) {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Authorized history record is missing required identity or timestamp fields.',
            });
          }
          if (
            item.summary !== undefined &&
            item.summary !== null &&
            (typeof item.summary !== 'string' || item.summary.length > 500)
          ) {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Authorized history record summary must be a string up to 500 characters.',
            });
          }
          if (
            item.image_sha256 !== undefined &&
            item.image_sha256 !== null &&
            (typeof item.image_sha256 !== 'string' || !/^[a-f0-9]{64}$/i.test(item.image_sha256))
          ) {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Authorized history record image_sha256 must be a valid SHA-256 hex digest.',
            });
          }
          if (
            item.quality_status !== undefined &&
            item.quality_status !== null &&
            (typeof item.quality_status !== 'string' || item.quality_status.length > 32)
          ) {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Authorized history record quality_status must be a string up to 32 characters.',
            });
          }
          if (item.image_available !== undefined && typeof item.image_available !== 'boolean') {
            throw new ApiError({
              statusCode: HTTP_STATUS.BAD_REQUEST,
              code: 'INVALID_HISTORY_RECORDS',
              message: 'Authorized history record image_available must be a boolean.',
            });
          }
        }
        const serializedHistory = JSON.stringify(historyRecords);
        if (Buffer.byteLength(serializedHistory, 'utf8') > MAX_HISTORY_JSON_BYTES) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'INVALID_HISTORY_RECORDS',
            message: `Authorized history records exceed maximum permitted size (${MAX_HISTORY_JSON_BYTES} bytes).`,
          });
        }
        formData.append('history_records', serializedHistory);
      }

      return postMultipart('/agent/analyze', formData, {
        userId,
        timeoutOverrideMs: analysisTimeoutMs,
      });
    },

    /**
     * Request an in-memory, safety-validated educational PDF report from Python agent-service.
     * Validates PDF content type and %PDF- magic header before returning bytes.
     */
    async generateReportPdf({ userId, reportPayload }) {
      if (!isPlainObject(reportPayload)) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'INVALID_REPORT_PAYLOAD',
          message: 'Report payload must be a JSON object.',
        });
      }
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      timer.unref?.();

      let response;
      try {
        response = await fetchImpl(`${normalizedBaseUrl}/api/v1/reports/pdf`, {
          method: 'POST',
          headers: {
            ...buildAuthHeaders(userId),
            'Content-Type': 'application/json',
            Accept: 'application/pdf, application/json',
          },
          body: JSON.stringify(reportPayload),
          signal: controller.signal,
        });
      } catch (error) {
        clearTimeout(timer);
        if (error instanceof ApiError) throw error;
        if (error?.name === 'AbortError') {
          throw new ApiError({
            statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
            code: 'AGENT_SERVICE_TIMEOUT',
            message: 'PDF report generation timed out. Please try again later.',
          });
        }
        logger?.warn?.('Agent PDF service request failed', { endpoint: '/api/v1/reports/pdf', error });
        throw new ApiError({
          statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
          code: 'AGENT_SERVICE_UNAVAILABLE',
          message: 'The PDF report service is currently unavailable.',
        });
      }

      try {
        const contentType = String(response.headers?.get?.('content-type') || '').toLowerCase();
        if (!response.ok) {
          let json = null;
          try {
            const rawText = typeof response.text === 'function' ? await response.text() : '';
            if (rawText.trim() && contentType.includes('application/json')) {
              json = JSON.parse(rawText);
            }
          } catch {
            // Leave json null and fall back to safe generic error below.
          }
          const remoteErr = isPlainObject(json?.error) ? json.error : {};
          const rawCode =
            typeof remoteErr.code === 'string' ? remoteErr.code.trim().toUpperCase() : '';
          if (
            response.status === HTTP_STATUS.UNAUTHORIZED ||
            INTERNAL_AUTH_ERROR_CODES.has(rawCode)
          ) {
            logger?.warn?.('Agent PDF service authentication rejected', {
              statusCode: response.status,
              remoteCode: rawCode || 'UNAUTHORIZED',
            });
            throw new ApiError({
              statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
              code: 'AGENT_SERVICE_AUTH_FAILED',
              message: 'The PDF report service is temporarily unavailable.',
            });
          }
          const safeStatus =
            response.status >= 400 && response.status < 600
              ? response.status
              : HTTP_STATUS.SERVICE_UNAVAILABLE;
          const safeCode = safeStatus >= 500 ? 'AGENT_SERVICE_ERROR' : sanitizeRemoteCode(rawCode);
          throw new ApiError({
            statusCode: safeStatus,
            code: safeStatus === 504 ? 'AGENT_SERVICE_TIMEOUT' : safeCode,
            message: buildPublicRemoteErrorMessage(safeStatus, safeCode),
          });
        }

        const arrayBuf = await response.arrayBuffer();
        const buffer = Buffer.from(arrayBuf);
        const MAX_REPORT_PDF_BYTES = 20 * 1024 * 1024;
        const hasPdfHeader = buffer.length >= 5 && buffer.subarray(0, 5).toString('ascii') === '%PDF-';
        const hasPdfTrailer =
          buffer.length >= 10 &&
          buffer.subarray(Math.max(0, buffer.length - 1024)).toString('ascii').includes('%%EOF');
        if (
          !contentType.includes('application/pdf') ||
          !hasPdfHeader ||
          !hasPdfTrailer ||
          buffer.length > MAX_REPORT_PDF_BYTES
        ) {
          logger?.warn?.('Agent PDF service returned invalid PDF response', {
            statusCode: response.status,
            contentType,
            byteLength: buffer.length,
          });
          throw new ApiError({
            statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
            code: 'INVALID_AGENT_RESPONSE',
            message: 'The PDF report service returned an invalid document.',
          });
        }
        return { buffer, contentType: 'application/pdf' };
      } finally {
        clearTimeout(timer);
      }
    },
  };
}
