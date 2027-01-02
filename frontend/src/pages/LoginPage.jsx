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
    <div className="auth-layout">
      <div className="auth-photo" aria-hidden="true">
        <img src="/skin-journal.webp" alt="" />
        <aside>One photograph at a time.</aside>
      </div>
      <section className="auth-form">
        <p className="eyebrow">Welcome back</p>
        <h1>Sign In</h1>
        <p>Sign in to see your photographs and assessments.</p>

        {registrationSuccess ? (
          <div
            role="status"
            className="mt-4 notice"
          >
            Account created successfully. Sign in with your credentials to continue.
          </div>
        ) : null}

        {sessionExpiredNotice ? (
          <div
            role="status"
            className="mt-4 warning"
          >
            {sessionExpiredNotice}
          </div>
        ) : null}

        {logoutNotice ? (
          <div
            role="status"
            className="mt-4 warning"
          >
            Your local authentication state has been cleared, but the server may not have confirmed
            cookie removal ({logoutNotice}).
          </div>
        ) : null}

        {formError ? (
          <div
            role="alert"
            className="mt-4 error"
          >
            {formError}
          </div>
        ) : null}

        <form onSubmit={handleSubmit} noValidate >
          <AuthFormField
            id="login-email"
            name="email"
            type="email"
            label="Email Address"
            value={email}
            onChange={handleEmailChange}
            autoComplete="email"
            placeholder="you@example.com"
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
            className="btn primary"
          >
            {isSubmitting ? 'Signing in...' : 'Sign In'}
          </button>
        </form>

        <p className="mt-6 text-center caption">
          Don&apos;t have an account?{' '}
          <Link to={ROUTES.REGISTER} className="font-bold underline">
            Create an account
          </Link>
        </p>
      </section>
    </div>
  );
}
