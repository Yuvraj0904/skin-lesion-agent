export const ROUTES = Object.freeze({
  HOME: '/',
  LOGIN: '/login',
  REGISTER: '/register',
  DASHBOARD: '/dashboard',
  LESIONS: '/lesions',
  LESION_DETAIL: '/lesions/:lesionId',
  STATUS: '/status',
});

export function buildLesionDetailRoute(lesionId) {
  return `/lesions/${encodeURIComponent(String(lesionId || ''))}`;
}
