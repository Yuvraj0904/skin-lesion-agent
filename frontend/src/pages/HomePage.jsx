import { Link } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';

const ARCHITECTURE_LAYERS = [
  {
    title: 'Frontend Presentation Layer',
    stack: 'React.js + Vite + Tailwind CSS + React Router + Axios',
    status: 'Auth Integrated',
  },
  {
    title: 'Application Backend API',
    stack: 'Node.js (ESM) + Express.js + Mongoose + Helmet + Rate Limiting',
    status: 'Auth & Sessions Ready',
  },
  {
    title: 'Agentic AI Service',
    stack: 'Python + FastAPI + Pydantic (LangGraph, Gemini, OpenCV in later phases)',
    status: 'Foundation Ready',
  },
];

export function HomePage() {
  const { isAuthenticated, isLoading } = useAuth();

  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-8 shadow-xl">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
          Phase 2 — Secure Authentication
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">
          Agentic AI-Based Skin Lesion Analysis &amp; Risk Awareness System
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-300">
          Modular three-tier architecture designed with strict separation of concerns, centralized
          environment validation, HTTP-only cookie authentication, and non-blocking service boundaries.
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
