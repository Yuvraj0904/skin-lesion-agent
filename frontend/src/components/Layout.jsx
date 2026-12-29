import { Link, NavLink, Outlet, useNavigate } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAppContext } from '../context/AppContext.jsx';
import { useAuth } from '../context/AuthContext.jsx';

export function Layout() {
  const { appName, phase } = useAppContext();
  const { isAuthenticated, isLoading, isLoggingOut, logout, user } = useAuth();
  const navigate = useNavigate();

  const navLinkClass = ({ isActive }) =>
    `rounded-lg px-1 py-2 text-center sm:px-3 sm:py-1.5 text-sm font-medium transition-colors ${
      isActive
        ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/30'
        : 'text-slate-300 hover:bg-slate-800 hover:text-white'
    }`;

  async function handleLogout() {
    await logout();
    navigate(ROUTES.LOGIN, { replace: true });
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <Link to={ROUTES.HOME} className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-300 font-bold border border-cyan-500/30">
              DG
            </span>
            <div>
              <p className="text-sm font-semibold text-white">{appName}</p>
              <p className="text-xs text-slate-400">{phase}</p>
            </div>
          </Link>

          <nav className="grid w-full grid-cols-2 items-center gap-2 sm:flex sm:w-auto sm:flex-wrap" aria-label="Main navigation">
            <NavLink to={ROUTES.HOME} className={navLinkClass} end>
              Overview
            </NavLink>
            <NavLink to={ROUTES.STATUS} className={navLinkClass}>
              System Health
            </NavLink>

            {isAuthenticated ? (
              <>
                <NavLink to={ROUTES.DASHBOARD} className={navLinkClass}>
                  Dashboard
                </NavLink>
                <NavLink to={ROUTES.LESIONS} className={navLinkClass}>
                  Lesion History
                </NavLink>
                <span className="hidden max-w-48 break-words px-2 text-xs text-slate-400 sm:inline">
                  {user?.name}
                </span>
                <button
                  type="button"
                  onClick={handleLogout}
                  disabled={isLoggingOut}
                  className="col-span-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-sm font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {isLoggingOut ? 'Signing out...' : 'Sign Out'}
                </button>
              </>
            ) : !isLoading ? (
              <>
                <NavLink to={ROUTES.LOGIN} className={navLinkClass}>
                  Sign In
                </NavLink>
                <NavLink to={ROUTES.REGISTER} className={navLinkClass}>
                  Register
                </NavLink>
              </>
            ) : (
              <span className="px-3 py-1.5 text-xs text-slate-400">Checking session...</span>
            )}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">
        <Outlet />
      </main>

      <footer className="border-t border-slate-800 px-4 py-5 text-center text-xs text-slate-400">
        Agentic AI-Based Skin Lesion Analysis &amp; Risk Awareness System — Educational &amp; Awareness Use Only
      </footer>
    </div>
  );
}
