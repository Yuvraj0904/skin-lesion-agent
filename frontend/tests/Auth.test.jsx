import { StrictMode } from 'react';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ROUTES } from '../src/constants/routes.js';
import { AppProvider } from '../src/context/AppContext.jsx';
import { useAuth } from '../src/context/AuthContext.jsx';
import { extractSafeUser } from '../src/features/auth/api/authApi.js';
import { sanitizeInternalRedirectPath } from '../src/features/auth/utils/authValidation.js';
import * as healthApi from '../src/features/health/api/healthApi.js';
import { AppRoutes } from '../src/routes/AppRouter.jsx';
import { createApiClient, normalizeApiError } from '../src/services/apiClient.js';

function createHttpError(statusCode, code, message, details = undefined) {
  const err = new Error(message);
  err.statusCode = statusCode;
  err.code = code;
  err.isNetworkError = false;
  err.isServerError = statusCode >= 500;
  err.details = details || [];
  return err;
}

function createSampleUser(overrides = {}) {
  return {
    id: '507f1f77bcf86cd799439011',
    name: 'Dr. Alice Smith',
    email: 'alice.smith@example.com',
    createdAt: '2026-12-01T10:00:00.000Z',
    updatedAt: '2026-12-02T12:00:00.000Z',
    ...overrides,
  };
}

function createMockAuthApi(overrides = {}) {
  return {
    getCurrentUser: vi.fn().mockRejectedValue(
      createHttpError(401, 'UNAUTHORIZED', 'Authentication required.'),
    ),
    login: vi.fn().mockResolvedValue(createSampleUser()),
    register: vi.fn().mockResolvedValue(createSampleUser()),
    logout: vi.fn().mockResolvedValue({ success: true, data: null }),
    ...overrides,
  };
}

function renderWithRouter(authApi, initialEntries = ['/']) {
  return render(
    <AppProvider authApi={authApi}>
      <MemoryRouter initialEntries={initialEntries}>
        <AppRoutes />
      </MemoryRouter>
    </AppProvider>,
  );
}

describe('Frontend Authentication Integration (Phase 2.7)', () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    vi.restoreAllMocks();
  });

  it('configures Axios with VITE_API_BASE_URL, withCredentials=true, and normalizes backend/network errors safely', () => {
    const client = createApiClient('http://localhost:5000/api');
    expect(client.defaults.baseURL).toBe('http://localhost:5000/api');
    expect(client.defaults.withCredentials).toBe(true);

    const validationErr = normalizeApiError({
      response: {
        status: 400,
        data: {
          error: {
            code: 'VALIDATION_ERROR',
            message: 'Request validation failed.',
            details: [{ field: 'email', message: 'Please provide a valid email address.' }],
          },
        },
      },
      config: { data: '{"password":"SuperSecret123!"}' },
    });
    expect(validationErr.statusCode).toBe(400);
    expect(validationErr.code).toBe('VALIDATION_ERROR');
    expect(validationErr.details).toEqual([
      { field: 'email', message: 'Please provide a valid email address.' },
    ]);
    expect(JSON.stringify(validationErr)).not.toContain('SuperSecret123!');

    const networkErr = normalizeApiError({ message: 'Network Error' });
    expect(networkErr.isNetworkError).toBe(true);
    expect(networkErr.statusCode).toBeNull();
    expect(networkErr.message).toMatch(/Unable to reach the server/i);

    const serverErr = normalizeApiError({
      response: { status: 503, data: {} },
    });
    expect(serverErr.isServerError).toBe(true);
    expect(serverErr.statusCode).toBe(503);
    expect(serverErr.message).toBe('An unexpected server error occurred. Please try again later.');

    const allowlisted = [
      ['AGENT_SERVICE_TIMEOUT', /timed out before finishing/i],
      ['AGENT_SERVICE_UNAVAILABLE', /currently unavailable/i],
      ['AGENT_SERVICE_AUTH_FAILED', /service configuration issue/i],
      ['INVALID_AGENT_RESPONSE', /invalid response/i],
      ['AGENT_SERVICE_ERROR', /could not complete/i],
    ];
    for (const [code, pattern] of allowlisted) {
      const normalized = normalizeApiError({
        response: {
          status: 503,
          data: {
            error: {
              code,
              message: 'SECRET_INTERNAL_STACK_TRACE /etc/passwd AIzaFake',
            },
          },
        },
      });
      expect(normalized.code).toBe(code);
      expect(normalized.message).toMatch(pattern);
      expect(normalized.message).not.toContain('SECRET_INTERNAL_STACK_TRACE');
      expect(normalized.message).not.toContain('/etc/passwd');
      expect(normalized.message).not.toContain('AIzaFake');
    }

    const unknown500 = normalizeApiError({
      response: {
        status: 500,
        data: { error: { code: 'SOME_INTERNAL_CRASH', message: 'MongoError password=abc' } },
      },
    });
    expect(unknown500.message).toBe('An unexpected server error occurred. Please try again later.');
    expect(unknown500.message).not.toContain('MongoError');
  });

  it('guards server error allowlist against prototype keys and malformed error codes', () => {
    const genericSafeMessage = 'An unexpected server error occurred. Please try again later.';
    const dangerousOrMalformedCodes = [
      'constructor',
      'toString',
      '__proto__',
      'valueOf',
      'hasOwnProperty',
      'UNKNOWN_SERVER_CODE',
      '',
      '   ',
      null,
      undefined,
      503,
      { nested: true },
      ['AGENT_SERVICE_TIMEOUT'],
    ];

    for (const badCode of dangerousOrMalformedCodes) {
      const normalized = normalizeApiError({
        response: {
          status: 502,
          data: {
            error: {
              code: badCode,
              message: 'SECRET_UPSTREAM_FAILURE details',
            },
          },
        },
      });
      expect(normalized.isServerError).toBe(true);
      expect(normalized.message).toBe(genericSafeMessage);
      expect(typeof normalized.message).toBe('string');
      expect(normalized.message).not.toContain('SECRET_UPSTREAM_FAILURE');
      expect(normalized.message).not.toContain('function Object');
      expect(normalized.message).not.toContain('[object Object]');
    }
  });

  it('extractSafeUser strips sensitive/internal fields and rejects invalid user payloads', () => {
    const safe = extractSafeUser({
      id: '507f1f77bcf86cd799439011',
      name: 'Alice',
      email: 'alice@example.com',
      createdAt: '2026-12-01T00:00:00.000Z',
      updatedAt: '2026-12-01T00:00:00.000Z',
      password: 'hashed-password-leak',
      token: 'eyJ.fake.jwt',
      __v: 0,
      role: 'admin',
    });

    expect(Object.keys(safe).sort()).toEqual(['createdAt', 'email', 'id', 'name', 'updatedAt']);
    expect(safe.password).toBeUndefined();
    expect(safe.token).toBeUndefined();
    expect(safe.__v).toBeUndefined();
    expect(safe.role).toBeUndefined();

    expect(() => extractSafeUser(null)).toThrow();
    expect(() => extractSafeUser({ id: '', name: 'A', email: 'a@b.com' })).toThrow();
    expect(sanitizeInternalRedirectPath({ from: { pathname: '//evil.example.com' } })).toBe(
      ROUTES.DASHBOARD,
    );
  });

  it('restores authenticated session once on startup (even under StrictMode) and avoids storage tokens', async () => {
    const sampleUser = createSampleUser();
    const authApi = createMockAuthApi({
      getCurrentUser: vi.fn().mockResolvedValue(sampleUser),
    });

    render(
      <StrictMode>
        <AppProvider authApi={authApi}>
          <MemoryRouter initialEntries={[ROUTES.DASHBOARD]}>
            <AppRoutes />
          </MemoryRouter>
        </AppProvider>
      </StrictMode>,
    );

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });

    expect(authApi.getCurrentUser).toHaveBeenCalledTimes(1);
    expect(screen.getByText('alice.smith@example.com')).toBeInTheDocument();
    expect(screen.queryByText('507f1f77bcf86cd799439011')).not.toBeInTheDocument();
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it('shows loading state before redirecting and preserves intended destination on unauthenticated access', async () => {
    let resolveSession;
    const authApi = createMockAuthApi({
      getCurrentUser: vi.fn(
        () =>
          new Promise((_resolve, reject) => {
            resolveSession = () =>
              reject(createHttpError(401, 'UNAUTHORIZED', 'Authentication required.'));
          }),
      ),
    });

    renderWithRouter(authApi, [ROUTES.DASHBOARD]);

    expect(screen.getByRole('status')).toHaveTextContent(/Verifying Session/i);
    expect(screen.queryByRole('heading', { name: /Sign In/i })).not.toBeInTheDocument();

    await act(async () => {
      resolveSession();
    });

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
    });

    // Logging in from the redirected /login page navigates to the preserved /dashboard destination
    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: 'alice.smith@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'ValidPassword123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^Sign In$/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });
  });

  it('handles HTTP 500 and network failures during session check separately from 401 and allows retry', async () => {
    const networkErr = new Error('Unable to reach the server.');
    networkErr.isNetworkError = true;
    networkErr.statusCode = null;
    const server500Err = createHttpError(500, 'INTERNAL_ERROR', 'Internal server error.');

    const sampleUser = createSampleUser();
    const authApi = createMockAuthApi({
      getCurrentUser: vi
        .fn()
        .mockRejectedValueOnce(server500Err)
        .mockRejectedValueOnce(networkErr)
        .mockResolvedValueOnce(sampleUser),
    });

    renderWithRouter(authApi, [ROUTES.DASHBOARD]);

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /Unable to Verify Authentication Status/i }),
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Retry Session Check/i }));

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /Unable to Verify Authentication Status/i }),
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Retry Session Check/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });
    expect(authApi.getCurrentUser).toHaveBeenCalledTimes(3);
  });

  it('prevents stale startup /auth/me or slow logout responses from overwriting newer login state', async () => {
    let rejectInitialMe;
    let resolveSlowLogout;
    const authApi = createMockAuthApi({
      getCurrentUser: vi.fn(
        () =>
          new Promise((_resolve, reject) => {
            rejectInitialMe = () =>
              reject(createHttpError(401, 'UNAUTHORIZED', 'Authentication required.'));
          }),
      ),
      login: vi.fn().mockResolvedValue(createSampleUser({ name: 'Dr. Race Safe' })),
      logout: vi.fn(
        () =>
          new Promise((resolve) => {
            resolveSlowLogout = () => resolve({ success: true, data: null });
          }),
      ),
    });

    function Probe() {
      const { user, isAuthenticated, login, logout } = useAuth();
      return (
        <div>
          <span data-testid="auth-state">{isAuthenticated ? user.name : 'anon'}</span>
          <button
            type="button"
            onClick={() => login({ email: 'race@example.com', password: 'StrongPassword123!' })}
          >
            Trigger Login
          </button>
          <button type="button" onClick={() => logout()}>
            Trigger Logout
          </button>
        </div>
      );
    }

    render(
      <AppProvider authApi={authApi}>
        <Probe />
      </AppProvider>,
    );

    fireEvent.click(screen.getByRole('button', { name: /Trigger Login/i }));

    await waitFor(() => {
      expect(screen.getByTestId('auth-state')).toHaveTextContent('Dr. Race Safe');
    });

    await act(async () => {
      rejectInitialMe();
    });
    expect(screen.getByTestId('auth-state')).toHaveTextContent('Dr. Race Safe');

    // Start slow logout, then immediately perform newer login before logout finishes
    fireEvent.click(screen.getByRole('button', { name: /Trigger Logout/i }));
    fireEvent.click(screen.getByRole('button', { name: /Trigger Login/i }));

    await act(async () => {
      resolveSlowLogout();
    });

    expect(screen.getByTestId('auth-state')).toHaveTextContent('Dr. Race Safe');
  });

  it('validates login inputs, prevents duplicate submissions, handles 401 safely, and preserves password whitespace', async () => {
    let resolveLogin;
    const authApi = createMockAuthApi({
      login: vi
        .fn()
        .mockRejectedValueOnce(createHttpError(401, 'INVALID_CREDENTIALS', 'Invalid email or password.'))
        .mockImplementationOnce(
          () =>
            new Promise((resolve) => {
              resolveLogin = () => resolve(createSampleUser());
            }),
        ),
    });

    renderWithRouter(authApi, [ROUTES.LOGIN]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
    });

    // Client-side validation blocks empty/invalid submit before API call
    fireEvent.click(screen.getByRole('button', { name: /^Sign In$/i }));
    expect(screen.getByText(/Email is required\./i)).toBeInTheDocument();
    expect(screen.getByText(/Password is required\./i)).toBeInTheDocument();
    expect(authApi.login).not.toHaveBeenCalled();

    // Generic 401 error
    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: 'alice.smith@example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'WrongPassword123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /^Sign In$/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent('Invalid email or password.');
    });

    // Pending state prevents duplicate submissions and preserves spaces in password
    const paddedPassword = '  KeepSpacesPassword123!  ';
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: paddedPassword },
    });

    const submitButton = screen.getByRole('button', { name: /^Sign In$/i });
    fireEvent.click(submitButton);
    fireEvent.click(submitButton);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Signing in\.\.\./i })).toBeDisabled();
    });
    expect(authApi.login).toHaveBeenCalledTimes(2);
    expect(authApi.login).toHaveBeenLastCalledWith({
      email: 'alice.smith@example.com',
      password: paddedPassword,
    });

    await act(async () => {
      resolveLogin();
    });

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });
  });

  it('validates registration form, displays backend errors, and redirects to login on success without auto-authenticating', async () => {
    const authApi = createMockAuthApi({
      register: vi
        .fn()
        .mockRejectedValueOnce(
          createHttpError(400, 'VALIDATION_ERROR', 'Request validation failed.', [
            { field: 'email', message: 'Please provide a valid email address.' },
          ]),
        )
        .mockResolvedValueOnce(
          createSampleUser({ name: 'Dr. Bob Lee', email: 'bob.lee@example.com' }),
        ),
    });

    renderWithRouter(authApi, [ROUTES.REGISTER]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Create Account/i })).toBeInTheDocument();
    });

    // Client-side validation checks
    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: 'A' } });
    fireEvent.change(screen.getByLabelText(/Email Address/i), { target: { value: 'bad-email' } });
    fireEvent.change(screen.getByLabelText(/Password/i), { target: { value: 'short' } });
    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    expect(screen.getByText(/Name must be at least 2 characters long\./i)).toBeInTheDocument();
    expect(screen.getByText(/Please enter a valid email address\./i)).toBeInTheDocument();
    expect(screen.getByText(/Password must be at least 8 characters long\./i)).toBeInTheDocument();
    expect(authApi.register).not.toHaveBeenCalled();

    // Backend validation error mapping
    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: 'Dr. Bob Lee' } });
    fireEvent.change(screen.getByLabelText(/Email Address/i), {
      target: { value: 'Bob.Lee@Example.com' },
    });
    fireEvent.change(screen.getByLabelText(/Password/i), {
      target: { value: 'StrongPassword123!' },
    });
    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    await waitFor(() => {
      expect(screen.getByText('Please provide a valid email address.')).toBeInTheDocument();
    });

    // Successful registration redirects to Sign In page (not Dashboard)
    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
    });
    expect(screen.getByText(/Account created successfully/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/Email Address/i)).toHaveValue('bob.lee@example.com');
  });

  it('logs out cleanly, clears user state even on network failure, prevents duplicate clicks, and blocks protected access', async () => {
    const sampleUser = createSampleUser();
    const networkErr = new Error('Unable to reach the server.');
    networkErr.isNetworkError = true;

    let rejectLogout;
    const authApi = createMockAuthApi({
      getCurrentUser: vi.fn().mockResolvedValue(sampleUser),
      logout: vi.fn(
        () =>
          new Promise((_resolve, reject) => {
            rejectLogout = () => reject(networkErr);
          }),
      ),
    });

    renderWithRouter(authApi, [ROUTES.DASHBOARD]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });

    // Rapid duplicate clicks while logout is pending trigger only one API call
    const logoutButtons = screen.getAllByRole('button', { name: /Sign Out/i });
    fireEvent.click(logoutButtons[0]);
    fireEvent.click(logoutButtons[0]);

    expect(authApi.logout).toHaveBeenCalledTimes(1);
    expect(screen.getAllByRole('button', { name: /Signing out\.\.\./i })[0]).toBeDisabled();

    await act(async () => {
      rejectLogout();
    });

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Sign In/i })).toBeInTheDocument();
    });

    expect(
      screen.getByText(/local authentication state has been cleared, but the server may not have confirmed cookie removal/i),
    ).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Dashboard/i })).not.toBeInTheDocument();
  });

  it('redirects already-authenticated users away from login, handles 409 conflicts, and enforces AuthProvider boundary', async () => {
    function OutsideConsumer() {
      useAuth();
      return null;
    }
    expect(() => render(<OutsideConsumer />)).toThrow(/AuthProvider/);

    const authenticatedApi = createMockAuthApi({
      getCurrentUser: vi.fn().mockResolvedValue(createSampleUser()),
    });
    const loginView = renderWithRouter(authenticatedApi, [ROUTES.LOGIN]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });
    expect(screen.getByRole('link', { name: /^Dashboard$/i })).toHaveAttribute('aria-current', 'page');
    loginView.unmount();

    const conflictApi = createMockAuthApi({
      register: vi
        .fn()
        .mockRejectedValueOnce(
          createHttpError(409, 'EMAIL_ALREADY_EXISTS', 'An account with this email address already exists.'),
        ),
    });
    renderWithRouter(conflictApi, [ROUTES.REGISTER]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Create Account/i })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: 'Dr. Alice' } });
    fireEvent.change(screen.getByLabelText(/Email Address/i), { target: { value: 'alice@example.com' } });
    fireEvent.change(screen.getByLabelText(/Password/i), { target: { value: 'StrongPassword123!' } });
    fireEvent.click(screen.getByRole('button', { name: /Create Account/i }));

    await waitFor(() => {
      expect(screen.getByRole('alert')).toHaveTextContent(
        'An account with this email address already exists.',
      );
    });
  });

  it('redirects already-authenticated users visiting /register to /dashboard', async () => {
    const authenticatedApi = createMockAuthApi({
      getCurrentUser: vi.fn().mockResolvedValue(createSampleUser()),
    });

    renderWithRouter(authenticatedApi, [ROUTES.REGISTER]);

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: /Welcome, Dr\. Alice Smith/i })).toBeInTheDocument();
    });

    expect(screen.getByRole('link', { name: /^Dashboard$/i })).toHaveAttribute('aria-current', 'page');
    expect(screen.getByText('alice.smith@example.com')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: /Create Account/i })).not.toBeInTheDocument();
  });

  it('keeps public overview and system health pages accessible when unauthenticated', async () => {
    vi.spyOn(healthApi, 'fetchBackendHealth').mockResolvedValue({
      success: true,
      data: {
        status: 'ok',
        environment: 'test',
        uptimeSeconds: 12.3,
        timestamp: '2026-12-17T15:00:00.000Z',
        dependencies: { mongodb: { status: 'connected' } },
      },
    });
    const authApi = createMockAuthApi();
    renderWithRouter(authApi, [ROUTES.STATUS]);

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /System Health & Diagnostics/i }),
      ).toBeInTheDocument();
      expect(screen.getByText('connected')).toBeInTheDocument();
    });
  });
});
