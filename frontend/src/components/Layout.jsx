import { Link, NavLink, Outlet } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAppContext } from '../context/AppContext.jsx';

export function Layout() {
  const { appName, phase } = useAppContext();

  const navLinkClass = ({ isActive }) =>
    `rounded-lg px-3 py-1.5 text-sm font-medium transition-colors ${
      isActive
        ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/30'
        : 'text-slate-300 hover:bg-slate-800 hover:text-white'
    }`;

  return (
    <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
          <Link to={ROUTES.HOME} className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-cyan-500/20 text-cyan-300 font-bold border border-cyan-500/30">
              DG
            </span>
            <div>
              <p className="text-sm font-semibold text-white">{appName}</p>
              <p className="text-xs text-slate-400">{phase}</p>
            </div>
          </Link>

          <nav className="flex items-center gap-2" aria-label="Main navigation">
            <NavLink to={ROUTES.HOME} className={navLinkClass} end>
              Overview
            </NavLink>
            <NavLink to={ROUTES.STATUS} className={navLinkClass}>
              System Health
            </NavLink>
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">
        <Outlet />
      </main>

      <footer className="border-t border-slate-800 py-5 text-center text-xs text-slate-500">
        Agentic AI-Based Skin Lesion Analysis &amp; Risk Awareness System — Educational &amp; Awareness Use Only
      </footer>
    </div>
  );
}
