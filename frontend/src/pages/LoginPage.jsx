import { useRef, useState } from 'react';
import { Link, Navigate, useLocation, useNavigate } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';
import { AuthFormField } from '../features/auth/components/AuthFormField.jsx';
import {
  mapBackendValidationErrors,
  sanitizeInternalRedirectPath,
  validateLoginForm,
} from '../features/auth/utils/authValidation.js';

export function LoginPage() {
  const {
    isAuthenticated,
    isLoading,
    login,
    logoutNotice: contextLogoutNotice,
    sessionExpiredNotice: contextSessionExpiredNotice,
    clearLogoutNotice,
    clearSessionExpiredNotice,
  } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  const [email, setEmail] = useState(() =>
    typeof location.state?.registeredEmail === 'string' ? location.state.registeredEmail : '',
  );
  const [password, setPassword] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const submittingRef = useRef(false);

  const redirectTarget = sanitizeInternalRedirectPath(location.state, ROUTES.DASHBOARD);

  if (!isLoading && isAuthenticated) {
    return <Navigate to={redirectTarget} replace />;
  }

  function handleEmailChange(event) {
    setEmail(event.target.value);
    if (fieldErrors.email) {
      setFieldErrors((prev) => ({ ...prev, email: '' }));
    }
    if (formError) {
      setFormError('');
    }
    if (contextLogoutNotice) {
      clearLogoutNotice();
    }
    if (contextSessionExpiredNotice) {
      clearSessionExpiredNotice?.();
    }
  }

  function handlePasswordChange(event) {
    setPassword(event.target.value);
    if (fieldErrors.password) {
      setFieldErrors((prev) => ({ ...prev, password: '' }));
    }
    if (formError) {
      setFormError('');
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (submittingRef.current) {
      return;
    }

    const validationErrors = validateLoginForm({ email, password });
    if (Object.keys(validationErrors).length > 0) {
      setFieldErrors(validationErrors);
      setFormError('');
      return;
    }

    submittingRef.current = true;
    setIsSubmitting(true);
    setFieldErrors({});
    setFormError('');

    try {
      await login({ email, password });
      setPassword('');
      navigate(redirectTarget, { replace: true });
    } catch (error) {
      if (error?.statusCode === 401) {
        setFormError('Invalid email or password.');
      } else if (error?.statusCode === 400 && Array.isArray(error.details) && error.details.length > 0) {
        setFieldErrors(mapBackendValidationErrors(error.details));
        setFormError(error.message || 'Please check your login details and try again.');
      } else if (error?.isServerError) {
        setFormError('An unexpected server error occurred. Please try again later.');
      } else {
        setFormError(error?.message || 'Unable to sign in right now. Please try again.');
      }
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  }

  const registrationSuccess = Boolean(location.state?.registrationSuccess);
  const logoutNotice =
    typeof location.state?.logoutNotice === 'string'
      ? location.state.logoutNotice
      : contextLogoutNotice || '';
  const sessionExpiredNotice =
    typeof location.state?.sessionExpiredNotice === 'string'
      ? location.state.sessionExpiredNotice
      : contextSessionExpiredNotice || '';

  return (
    <div className="mx-auto max-w-md">
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-xl">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
          DermaGuard AI Account
        </p>
        <h1 className="mt-2 text-2xl font-bold text-white">Sign In</h1>
        <p className="mt-1 text-sm text-slate-400">
          Access your protected DermaGuard AI educational workspace.
        </p>

        {registrationSuccess ? (
          <div
            role="status"
            className="mt-5 rounded-xl border border-emerald-500/30 bg-emerald-950/30 p-3.5 text-sm text-emerald-200"
          >
            Account created successfully. Sign in with your credentials to continue.
          </div>
        ) : null}

        {sessionExpiredNotice ? (
          <div
            role="status"
            className="mt-5 rounded-xl border border-amber-500/30 bg-amber-950/30 p-3.5 text-sm text-amber-200"
          >
            {sessionExpiredNotice}
          </div>
        ) : null}

        {logoutNotice ? (
          <div
            role="status"
            className="mt-5 rounded-xl border border-amber-500/30 bg-amber-950/30 p-3.5 text-sm text-amber-200"
          >
            Your local authentication state has been cleared, but the server may not have confirmed
            cookie removal ({logoutNotice}).
          </div>
        ) : null}

        {formError ? (
          <div
            role="alert"
            className="mt-5 rounded-xl border border-rose-500/30 bg-rose-950/30 p-3.5 text-sm text-rose-200"
          >
            {formError}
          </div>
        ) : null}

        <form onSubmit={handleSubmit} noValidate className="mt-6 space-y-5">
          <AuthFormField
            id="login-email"
            name="email"
            type="email"
            label="Email Address"
            value={email}
            onChange={handleEmailChange}
            autoComplete="email"
            placeholder="clinician@example.com"
            error={fieldErrors.email}
            disabled={isSubmitting}
          />

          <AuthFormField
            id="login-password"
            name="password"
            type="password"
            label="Password"
            value={password}
            onChange={handlePasswordChange}
            autoComplete="current-password"
            placeholder="Enter your password"
            error={fieldErrors.password}
            disabled={isSubmitting}
          />

          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? 'Signing in...' : 'Sign In'}
          </button>
        </form>

        <p className="mt-6 text-center text-sm text-slate-400">
          Don&apos;t have an account?{' '}
          <Link to={ROUTES.REGISTER} className="font-medium text-cyan-300 hover:text-cyan-200">
            Create an account
          </Link>
        </p>
      </section>
    </div>
  );
}
