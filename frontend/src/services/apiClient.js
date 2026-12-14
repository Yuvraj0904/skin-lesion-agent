import axios from 'axios';
import { loadFrontendEnv } from '../config/env.js';

let cachedClient = null;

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
    (error) => {
      const apiError = error.response?.data?.error;
      const normalizedError = new Error(
        apiError?.message || error.message || 'Network request failed.',
      );
      normalizedError.code = apiError?.code || error.code || 'REQUEST_FAILED';
      normalizedError.statusCode = error.response?.status ?? null;
      return Promise.reject(normalizedError);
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
