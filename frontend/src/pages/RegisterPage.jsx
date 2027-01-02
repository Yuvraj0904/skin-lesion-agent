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
    <div className="auth-layout">
      <div className="auth-photo" aria-hidden="true">
        <img src="/skin-journal.webp" alt="" />
        <aside>One photograph at a time.</aside>
      </div>
      <section className="auth-form">
        <p className="eyebrow">Your skin journal</p>
        <h1>Create Account</h1>
        <p>Create an account to keep your photographs together.</p>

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
            hint="Use at least 8 characters, up to 72 bytes."
            error={fieldErrors.password}
            disabled={isSubmitting}
          />

          <button
            type="submit"
            disabled={isSubmitting}
            className="btn primary"
          >
            {isSubmitting ? 'Creating account...' : 'Create Account'}
          </button>
        </form>

        <p className="mt-6 text-center caption">
          Already have an account?{' '}
          <Link to={ROUTES.LOGIN} className="font-bold underline">
            Sign in
          </Link>
        </p>
      </section>
    </div>
  );
}
