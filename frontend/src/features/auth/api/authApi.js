import { API_ENDPOINTS } from '../../../constants/apiEndpoints.js';
import { getApiClient } from '../../../services/apiClient.js';

export function extractSafeUser(rawUser) {
  if (!rawUser || typeof rawUser !== 'object' || Array.isArray(rawUser)) {
    throw new Error('Invalid user profile payload received from server.');
  }

  if (
    typeof rawUser.id !== 'string' ||
    rawUser.id.trim().length === 0 ||
    typeof rawUser.name !== 'string' ||
    rawUser.name.trim().length === 0 ||
    typeof rawUser.email !== 'string' ||
    rawUser.email.trim().length === 0
  ) {
    throw new Error('Incomplete user profile payload received from server.');
  }

  return Object.freeze({
    id: rawUser.id,
    name: rawUser.name,
    email: rawUser.email,
    createdAt: rawUser.createdAt ?? null,
    updatedAt: rawUser.updatedAt ?? null,
  });
}

export async function registerUserRequest({ name, email, password }, client = getApiClient()) {
  const response = await client.post(API_ENDPOINTS.AUTH.REGISTER, {
    name,
    email,
    password,
  });
  return extractSafeUser(response.data?.data?.user);
}

export async function loginUserRequest({ email, password }, client = getApiClient()) {
  const response = await client.post(API_ENDPOINTS.AUTH.LOGIN, {
    email,
    password,
  });
  return extractSafeUser(response.data?.data?.user);
}

export async function fetchCurrentUserRequest(client = getApiClient()) {
  const response = await client.get(API_ENDPOINTS.AUTH.ME);
  return extractSafeUser(response.data?.data?.user);
}

export async function logoutUserRequest(client = getApiClient()) {
  const response = await client.post(API_ENDPOINTS.AUTH.LOGOUT);
  return response.data;
}

export const defaultAuthApi = Object.freeze({
  register: registerUserRequest,
  login: loginUserRequest,
  getCurrentUser: fetchCurrentUserRequest,
  logout: logoutUserRequest,
});
