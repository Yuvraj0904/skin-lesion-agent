import { loadFrontendEnv } from '../../../config/env.js';
import { API_ENDPOINTS } from '../../../constants/apiEndpoints.js';
import { getApiClient } from '../../../services/apiClient.js';

export const ALLOWED_IMAGE_MIME_TYPES = Object.freeze([
  'image/jpeg',
  'image/png',
  'image/webp',
]);
export const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;

/**
 * Resolve a backend-relative authorized API path (e.g. `/api/lesions/.../image`)
 * into an absolute URL against VITE_API_BASE_URL without duplicating `/api`.
 */
export function resolveAuthorizedAssetUrl(relativeApiPath, apiBaseUrl) {
  if (!relativeApiPath || typeof relativeApiPath !== 'string') {
    return null;
  }
  if (/^https?:\/\//i.test(relativeApiPath)) {
    return null;
  }
  const base = (apiBaseUrl ?? loadFrontendEnv().apiBaseUrl).replace(/\/+$/, '');
  const origin = base.replace(/\/api$/i, '');
  const path = relativeApiPath.startsWith('/') ? relativeApiPath : `/${relativeApiPath}`;
  return `${origin}${path}`;
}

export function validateImageFileClient(file) {
  if (!file) {
    return 'Please select an image file (JPEG, PNG, or WebP).';
  }
  if (!ALLOWED_IMAGE_MIME_TYPES.includes(file.type)) {
    return 'Only JPEG, PNG, and WebP image files are supported.';
  }
  if (file.size === 0) {
    return 'Selected image file is empty.';
  }
  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return 'Image file must not exceed 10 MB.';
  }
  return null;
}

export function createLesionsApi(getClient = getApiClient) {
  return {
    async modelStatus(signal) {
      const response = await getClient().get('/lesions/ml/status', { signal });
      return response.data.data;
    },

    async predictRecord(lesionId, recordId, signal) {
      const url = API_ENDPOINTS.LESIONS.RECORDS(lesionId);
      const response = await getClient().post(`${url}/${encodeURIComponent(recordId)}/predict`, {},
        { signal, timeout: 35000 });
      return response.data.data;
    },

    async listLesions() {
      const client = getClient();
      const response = await client.get(API_ENDPOINTS.LESIONS.LIST);
      return response.data?.data?.lesions ?? [];
    },

    async createLesion({ name, description = '', notes = '', imageFile = null }) {
      const client = getClient();
      if (imageFile) {
        const formData = new FormData();
        formData.append('name', name);
        if (description) formData.append('description', description);
        if (notes) formData.append('notes', notes);
        formData.append('image', imageFile);
        const response = await client.post(API_ENDPOINTS.LESIONS.CREATE, formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
          timeout: 35000,
        });
        return response.data?.data;
      }

      const payload = { name };
      if (description) payload.description = description;
      if (notes) payload.notes = notes;
      const response = await client.post(API_ENDPOINTS.LESIONS.CREATE, payload);
      return response.data?.data;
    },

    async getLesionDetails(lesionId, options = {}) {
      const client = getClient();
      const response = await client.get(
        API_ENDPOINTS.LESIONS.DETAIL(lesionId),
        options.signal ? { signal: options.signal } : undefined,
      );
      return response.data?.data;
    },

    async addImageRecord(lesionId, { imageFile, notes = '' }, options = {}) {
      const client = getClient();
      const formData = new FormData();
      if (notes) formData.append('notes', notes);
      formData.append('image', imageFile);
      const config = {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 35000,
      };
      if (options.signal) config.signal = options.signal;
      const response = await client.post(API_ENDPOINTS.LESIONS.RECORDS(lesionId), formData, config);
      return response.data?.data;
    },

    async requestComparison(
      lesionId,
      { previousRecordId, currentRecordId, confirmSameLesion },
      options = {},
    ) {
      const client = getClient();
      const config = { timeout: 45000 };
      if (options.signal) config.signal = options.signal;
      const response = await client.post(
        API_ENDPOINTS.LESIONS.COMPARISONS(lesionId),
        {
          previousRecordId,
          currentRecordId,
          confirmSameLesion,
        },
        config,
      );
      return response.data?.data?.comparison;
    },

    async getComparison(lesionId, comparisonId) {
      const client = getClient();
      const response = await client.get(
        API_ENDPOINTS.LESIONS.COMPARISON_DETAIL(lesionId, comparisonId),
      );
      return response.data?.data?.comparison;
    },

    async requestAgentAnalysis(
      lesionId,
      currentRecordId,
      { previousRecordId, confirmSameLesion },
      options = {},
    ) {
      const client = getClient();
      // Slightly exceeds backend AGENT_ANALYSIS_TIMEOUT_MS (105s) so structured 503 timeouts
      // arrive cleanly instead of Axios aborting prematurely with ECONNABORTED.
      const config = { timeout: 120000 };
      if (options.signal) config.signal = options.signal;
      const response = await client.post(
        API_ENDPOINTS.LESIONS.ANALYZE_RECORD(lesionId, currentRecordId),
        {
          previousRecordId,
          confirmSameLesion,
        },
        config,
      );
      return response.data?.data?.analysis;
    },

    async downloadReportPdf(lesionId, currentRecordId, reportPayload = {}, options = {}) {
      const client = getClient();
      const config = {
        responseType: 'blob',
        timeout: 45000,
        headers: { Accept: 'application/pdf, application/json' },
      };
      if (options.signal) config.signal = options.signal;

      try {
        const response = await client.post(
          API_ENDPOINTS.LESIONS.REPORT_PDF(lesionId, currentRecordId),
          reportPayload,
          config,
        );
        const disposition = String(
          response.headers?.['content-disposition'] ||
            response.headers?.get?.('content-disposition') ||
            '',
        );
        const filenameMatch = disposition.match(/filename="?([a-zA-Z0-9._-]{1,128})"?/i);
        const safeLesion = String(lesionId).replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 48);
        const safeRecord = String(currentRecordId).replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 48);
        const filename = filenameMatch?.[1] || `dermaguard-report-${safeLesion}-${safeRecord}.pdf`;
        const responseContentType = String(
          response.headers?.['content-type'] || response.headers?.get?.('content-type') || '',
        ).toLowerCase();
        if (
          !responseContentType.includes('application/pdf') ||
          !(response.data instanceof Blob) ||
          response.data.size === 0
        ) {
          throw new Error('The server did not return a valid PDF document.');
        }
        return { blob: response.data, filename };
      } catch (error) {
        // Axios wraps non-2xx JSON errors in a Blob when responseType === 'blob'.
        const rawBlob = error?.response?.data;
        if (rawBlob instanceof Blob && typeof rawBlob.text === 'function') {
          try {
            const parsed = JSON.parse(await rawBlob.text());
            const msg = parsed?.error?.message;
            if (typeof msg === 'string' && msg.trim()) {
              error.message = msg.trim();
            }
          } catch {
            // Preserve normalized Axios error message.
          }
        }
        throw error;
      }
    },
  };
}

export const defaultLesionsApi = createLesionsApi();
