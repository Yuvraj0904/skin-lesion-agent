export function loadFrontendEnv(rawEnv = import.meta.env) {
  const apiBaseUrl = rawEnv.VITE_API_BASE_URL?.trim();

  if (!apiBaseUrl) {
    throw new Error(
      'Missing mandatory frontend environment variable: VITE_API_BASE_URL. Copy frontend/.env.example to frontend/.env.',
    );
  }

  const isRelativePath = apiBaseUrl.startsWith('/');
  if (!isRelativePath) {
    let parsed;
    try {
      parsed = new URL(apiBaseUrl);
    } catch {
      throw new Error('VITE_API_BASE_URL must be a valid http(s) URL or relative path starting with "/".');
    }

    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error('VITE_API_BASE_URL must use http:// or https://.');
    }
  }

  return Object.freeze({
    apiBaseUrl: apiBaseUrl.replace(/\/+$/, ''),
    mode: rawEnv.MODE || 'development',
  });
}
