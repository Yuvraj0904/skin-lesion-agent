import axios from 'axios';
import { loadFrontendEnv } from '../config/env.js';

let cachedClient = null;

function sanitizeErrorDetails(rawDetails) {
  if (!Array.isArray(rawDetails)) {
    return [];
  }

  return rawDetails
    .filter((entry) => entry && typeof entry === 'object' && typeof entry.message === 'string')
    .map((entry) => ({
      field: typeof entry.field === 'string' ? entry.field : 'form',
      message: entry.message,
    }));
}

// Explicit allowlist of safe, non-leaking 5xx error codes mapped to static user-facing messages.
// Unknown 5xx errors and arbitrary upstream strings always fall back to the generic message.
const SAFE_SERVER_ERROR_MESSAGES = Object.freeze({
  AGENT_SERVICE_TIMEOUT:
    'The guided analysis service timed out before finishing. Please try again in a moment.',
  AGENT_SERVICE_UNAVAILABLE:
    'The image analysis service is currently unavailable. Please try again later.',
  AGENT_SERVICE_AUTH_FAILED:
    'The image analysis service is temporarily unavailable due to a service configuration issue.',
  INVALID_AGENT_RESPONSE:
    'The image analysis service returned an invalid response. Please try again later.',
  AGENT_SERVICE_ERROR:
    'The image analysis service could not complete this request. Please try again later.',
});

const SAFE_GENERIC_SERVER_MESSAGE =
  'An unexpected server error occurred. Please try again later.';

export function normalizeApiError(error) {
  if (error instanceof Error && Object.hasOwn(error, 'statusCode') && Object.hasOwn(error, 'isNetworkError')) {
    return error;
  }

  const response = error?.response;
  if (!response) {
    const isTimeout = error?.code === 'ECONNABORTED';
    const networkError = new Error(
      isTimeout
        ? 'Request timed out. Please try again.'
        : 'Unable to reach the server. Please check your connection and try again.',
    );
    networkError.code = error?.code || 'NETWORK_ERROR';
    networkError.statusCode = null;
    networkError.isNetworkError = true;
    networkError.isServerError = false;
    networkError.details = [];
    return networkError;
  }

  const statusCode = typeof response.status === 'number' ? response.status : null;
  const apiError = response.data?.error;
  const errorCode =
    typeof apiError?.code === 'string' && apiError.code.trim().length > 0
      ? apiError.code.trim()
      : 'REQUEST_FAILED';
  const isServerError = statusCode !== null && statusCode >= 500;

  let message;
  if (isServerError) {
    message = Object.hasOwn(SAFE_SERVER_ERROR_MESSAGES, errorCode)
      ? SAFE_SERVER_ERROR_MESSAGES[errorCode]
      : SAFE_GENERIC_SERVER_MESSAGE;
  } else {
    message =
      typeof apiError?.message === 'string' && apiError.message.trim().length > 0
        ? apiError.message
        : 'The request could not be completed.';
  }

  const normalizedError = new Error(message);
  normalizedError.code = errorCode;
  normalizedError.statusCode = statusCode;
  normalizedError.isNetworkError = false;
  normalizedError.isServerError = isServerError;
  normalizedError.details = sanitizeErrorDetails(apiError?.details);
  return normalizedError;
}

export function createApiClient(baseURL) {
  const client = axios.create({
    baseURL,
    timeout: 10000,
    withCredentials: true,
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
  });

  client.interceptors.response.use(
    (response) => response,
    async (error) => {
      // Axios also returns JSON errors as blobs on PDF requests. Parse before
      // normalization so the same server-message allowlist still applies.
      const response = error?.response;
      const body = response?.data;
      if (body instanceof Blob && body.size <= 65536 && typeof body.text === 'function') {
        try {
          response.data = JSON.parse(await body.text());
        } catch {
          // Non-JSON error bodies receive the normal generic message.
        }
      }
      throw normalizeApiError(error);
    },
  );

  return client;
}

export function getApiClient() {
  if (!cachedClient) {
    const env = loadFrontendEnv();
    cachedClient = createApiClient(env.apiBaseUrl);
  }
  return cachedClient;
}
