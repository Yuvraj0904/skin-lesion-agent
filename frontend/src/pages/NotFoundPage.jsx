import { Link } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';

export function NotFoundPage() {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-10 text-center">
      <p className="text-sm font-semibold text-cyan-400">404</p>
      <h1 className="mt-2 text-2xl font-bold text-white">Page Not Found</h1>
      <p className="mt-2 text-sm text-slate-400">
        The requested route does not exist in this application.
      </p>
      <Link
        to={ROUTES.HOME}
        className="mt-6 inline-block rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-white hover:bg-slate-700"
      >
        Return to Overview
      </Link>
    </div>
  );
}
