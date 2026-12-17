import { Link, Navigate, Outlet, useLocation } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';

export function ProtectedRoute({ children }) {
  const { isAuthenticated, isLoading, sessionStatus, sessionError, checkAuth } = useAuth();
  const location = useLocation();

  if (isLoading) {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mx-auto max-w-md rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center"
      >
        <div className="mx-auto h-8 w-8 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent" />
        <h1 className="mt-4 text-lg font-semibold text-white">Verifying Session</h1>
        <p className="mt-1 text-sm text-slate-400">
          Checking your authentication status with DermaGuard AI...
        </p>
      </div>
    );
  }

  if (!isAuthenticated && sessionStatus === 'error') {
    return (
      <div
        role="alert"
        className="mx-auto max-w-lg rounded-2xl border border-amber-500/30 bg-amber-950/20 p-6"
      >
        <h1 className="text-lg font-semibold text-amber-200">
          Unable to Verify Authentication Status
        </h1>
        <p className="mt-2 text-sm text-amber-100/80">
          {sessionError || 'The authentication service could not be reached.'}
        </p>
        <div className="mt-5 flex flex-wrap gap-3">
          <button
            type="button"
            onClick={() => checkAuth()}
            className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            Retry Session Check
          </button>
          <Link
            to={ROUTES.LOGIN}
            state={{ from: location }}
            className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Go to Sign In
          </Link>
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return <Navigate to={ROUTES.LOGIN} replace state={{ from: location }} />;
  }

  return children ?? <Outlet />;
}
