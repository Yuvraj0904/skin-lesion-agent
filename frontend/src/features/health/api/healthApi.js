import { API_ENDPOINTS } from '../../../constants/apiEndpoints.js';
import { getApiClient } from '../../../services/apiClient.js';

export async function fetchBackendHealth() {
  const client = getApiClient();
  const response = await client.get(API_ENDPOINTS.HEALTH);
  return response.data;
}
