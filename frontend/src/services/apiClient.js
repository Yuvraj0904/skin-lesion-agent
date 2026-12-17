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
  const isServerError = statusCode !== null && statusCode >= 500;

  let message;
  if (isServerError) {
    message = 'An unexpected server error occurred. Please try again later.';
  } else {
    message =
      typeof apiError?.message === 'string' && apiError.message.trim().length > 0
        ? apiError.message
        : 'The request could not be completed.';
  }

  const normalizedError = new Error(message);
  normalizedError.code =
    typeof apiError?.code === 'string' && apiError.code.trim().length > 0
      ? apiError.code
      : 'REQUEST_FAILED';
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
    (error) => Promise.reject(normalizeApiError(error)),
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
