export const API_ENDPOINTS = Object.freeze({
  HEALTH: '/health',
  AUTH: Object.freeze({
    REGISTER: '/auth/register',
    LOGIN: '/auth/login',
    LOGOUT: '/auth/logout',
    ME: '/auth/me',
  }),
  LESIONS: Object.freeze({
    LIST: '/lesions',
    CREATE: '/lesions',
    DETAIL: (lesionId) => `/lesions/${encodeURIComponent(lesionId)}`,
    RECORDS: (lesionId) => `/lesions/${encodeURIComponent(lesionId)}/records`,
    RECORD_IMAGE: (lesionId, recordId) =>
      `/lesions/${encodeURIComponent(lesionId)}/records/${encodeURIComponent(recordId)}/image`,
    ANALYZE_RECORD: (lesionId, currentRecordId) =>
      `/lesions/${encodeURIComponent(lesionId)}/records/${encodeURIComponent(currentRecordId)}/analyze`,
    REPORT_PDF: (lesionId, currentRecordId) =>
      `/lesions/${encodeURIComponent(lesionId)}/records/${encodeURIComponent(currentRecordId)}/report/pdf`,
    COMPARISONS: (lesionId) => `/lesions/${encodeURIComponent(lesionId)}/comparisons`,
    COMPARISON_DETAIL: (lesionId, comparisonId) =>
      `/lesions/${encodeURIComponent(lesionId)}/comparisons/${encodeURIComponent(comparisonId)}`,
    COMPARISON_ARTIFACT: (lesionId, comparisonId, artifactName) =>
      `/lesions/${encodeURIComponent(lesionId)}/comparisons/${encodeURIComponent(comparisonId)}/artifacts/${encodeURIComponent(artifactName)}`,
  }),
});
