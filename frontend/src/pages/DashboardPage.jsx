import { Link, useNavigate } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';
import { formatIsoTimestamp } from '../utils/formatters.js';

export function DashboardPage() {
  const { user, isLoading, isAuthenticated, isLoggingOut, logout } = useAuth();
  const navigate = useNavigate();

  if (isLoading) {
    return (
      <div
        role="status"
        className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center text-sm text-slate-300"
      >
        Loading your profile...
      </div>
    );
  }

  if (!isAuthenticated || !user) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8 text-center">
        <h1 className="text-xl font-semibold text-white">Session Unavailable</h1>
        <p className="mt-2 text-sm text-slate-400">
          Please sign in to view your DermaGuard AI dashboard.
        </p>
        <Link
          to={ROUTES.LOGIN}
          className="mt-5 inline-block rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
        >
          Sign In
        </Link>
      </div>
    );
  }

  async function handleLogout() {
    await logout();
    navigate(ROUTES.LOGIN, { replace: true });
  }

  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-8 shadow-xl">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
              Authenticated Workspace
            </p>
            <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">
              Welcome, {user.name}
            </h1>
            <p className="mt-2 max-w-2xl text-sm text-slate-300">
              Your DermaGuard AI account session is active using HTTP-only cookie authentication.
            </p>
          </div>

          <button
            type="button"
            onClick={handleLogout}
            disabled={isLoggingOut}
            className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-100 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isLoggingOut ? 'Signing out...' : 'Sign Out'}
          </button>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-xl">
        <h2 className="text-lg font-semibold text-white">Account Profile</h2>
        <p className="mt-1 text-sm text-slate-400">
          Verified profile details retrieved from <code className="text-cyan-300">GET /api/auth/me</code>.
        </p>

        <dl className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Full Name</dt>
            <dd className="mt-1 text-sm font-semibold text-white">{user.name}</dd>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Email Address</dt>
            <dd className="mt-1 break-words text-sm font-semibold text-white">{user.email}</dd>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <dt className="text-xs text-slate-400">Member Since</dt>
            <dd className="mt-1 text-sm font-semibold text-white">
              {formatIsoTimestamp(user.createdAt)}
            </dd>
          </div>
        </dl>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 shadow-xl">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-white">Historical Lesion Tracking</h2>
            <p className="mt-1 text-sm text-slate-400">
              Manage individual lesion records, upload timestamped follow-up photographs, and run
              explicitly confirmed photographic comparisons.
            </p>
          </div>
          <Link
            to={ROUTES.LESIONS}
            className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            Open Lesion History
          </Link>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/40 p-6">
        <h2 className="text-base font-semibold text-white">Educational Notice</h2>
        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          DermaGuard AI is an educational skin lesion awareness platform and does not provide
          medical diagnoses. Photographic comparisons reflect image differences only and never
          confirm biological change.
        </p>
      </section>
    </div>
  );
}
