import { Link } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';

const ARCHITECTURE_LAYERS = [
  {
    title: 'Frontend Presentation Layer',
    stack: 'React.js + Vite + Tailwind CSS + React Router + Axios — lesion timeline, comparisons, and safe educational reports',
    status: 'Interactive Web App',
  },
  {
    title: 'Application Backend API',
    stack: 'Node.js (ESM) + Express.js + Mongoose — JWT cookie auth, ownership checks, image integrity, and PDF delivery',
    status: 'Authenticated API',
  },
  {
    title: 'Agentic AI Service',
    stack: 'Python + FastAPI + OpenCV + LangGraph + Gemini + ReportLab — quality checks, comparison, safety validation, and PDF reports',
    status: 'AI & Imaging Engine',
  },
];

export function HomePage() {
  const { isAuthenticated, isLoading } = useAuth();

  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-8 shadow-xl">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
          Educational Tracking &amp; Risk Awareness
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">
          Agentic AI-Based Skin Lesion Analysis &amp; Risk Awareness System
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-300">
          DermaGuard AI helps you organize timestamped lesion photographs, review computational
          image quality and experimental visual features, run explicitly confirmed photographic
          comparisons, and export safety-validated educational PDF reports. Educational awareness
          only — not a medical diagnostic tool.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          {isAuthenticated ? (
            <Link
              to={ROUTES.DASHBOARD}
              className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
            >
              Open Dashboard
            </Link>
          ) : !isLoading ? (
            <>
              <Link
                to={ROUTES.LOGIN}
                className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
              >
                Sign In
              </Link>
              <Link
                to={ROUTES.REGISTER}
                className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-semibold text-slate-100 transition hover:bg-slate-700"
              >
                Create Account
              </Link>
            </>
          ) : null}

          <Link
            to={ROUTES.STATUS}
            className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm font-semibold text-cyan-300 transition hover:bg-slate-800"
          >
            Inspect System Health
          </Link>
        </div>
      </section>

      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {ARCHITECTURE_LAYERS.map((layer) => (
          <article
            key={layer.title}
            className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5"
          >
            <p className="text-xs font-medium text-cyan-300">{layer.status}</p>
            <h2 className="mt-1 text-base font-semibold text-white">{layer.title}</h2>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">{layer.stack}</p>
          </article>
        ))}
      </section>
    </div>
  );
}
