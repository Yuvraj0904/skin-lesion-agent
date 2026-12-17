import { useRef, useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';
import { AuthFormField } from '../features/auth/components/AuthFormField.jsx';
import {
  mapBackendValidationErrors,
  validateRegisterForm,
} from '../features/auth/utils/authValidation.js';

export function RegisterPage() {
  const { isAuthenticated, isLoading, register } = useAuth();
  const navigate = useNavigate();

  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const submittingRef = useRef(false);

  if (!isLoading && isAuthenticated) {
    return <Navigate to={ROUTES.DASHBOARD} replace />;
  }

  function clearError(field) {
    if (fieldErrors[field]) {
      setFieldErrors((prev) => ({ ...prev, [field]: '' }));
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

    const validationErrors = validateRegisterForm({ name, email, password });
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
      const registeredUser = await register({
        name: name.trim(),
        email: email.trim(),
        password,
      });
      setPassword('');
      navigate(ROUTES.LOGIN, {
        replace: true,
        state: {
          registrationSuccess: true,
          registeredEmail: registeredUser.email,
        },
      });
    } catch (error) {
      if (error?.statusCode === 400 && Array.isArray(error.details) && error.details.length > 0) {
        setFieldErrors(mapBackendValidationErrors(error.details));
        setFormError(error.message || 'Please review the highlighted fields.');
      } else if (error?.isServerError) {
        setFormError('An unexpected server error occurred. Please try again later.');
      } else {
        setFormError(error?.message || 'Unable to create your account right now.');
      }
    } finally {
      submittingRef.current = false;
      setIsSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-md">
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-8 shadow-xl">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
          DermaGuard AI Account
        </p>
        <h1 className="mt-2 text-2xl font-bold text-white">Create Account</h1>
        <p className="mt-1 text-sm text-slate-400">
          Register an account for educational skin lesion risk awareness tools.
        </p>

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
            id="register-name"
            name="name"
            type="text"
            label="Full Name"
            value={name}
            onChange={(event) => {
              setName(event.target.value);
              clearError('name');
            }}
            autoComplete="name"
            placeholder="Dr. Alice Smith"
            error={fieldErrors.name}
            disabled={isSubmitting}
          />

          <AuthFormField
            id="register-email"
            name="email"
            type="email"
            label="Email Address"
            value={email}
            onChange={(event) => {
              setEmail(event.target.value);
              clearError('email');
            }}
            autoComplete="email"
            placeholder="alice.smith@example.com"
            error={fieldErrors.email}
            disabled={isSubmitting}
          />

          <AuthFormField
            id="register-password"
            name="password"
            type="password"
            label="Password"
            value={password}
            onChange={(event) => {
              setPassword(event.target.value);
              clearError('password');
            }}
            autoComplete="new-password"
            placeholder="Minimum 8 characters"
            hint="Use 8 to 72 characters (up to 72 UTF-8 bytes)."
            error={fieldErrors.password}
            disabled={isSubmitting}
          />

          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? 'Creating account...' : 'Create Account'}
          </button>
        </form>

        <p className="mt-6 text-center text-sm text-slate-400">
          Already have an account?{' '}
          <Link to={ROUTES.LOGIN} className="font-medium text-cyan-300 hover:text-cyan-200">
            Sign in
          </Link>
        </p>
      </section>
    </div>
  );
}
