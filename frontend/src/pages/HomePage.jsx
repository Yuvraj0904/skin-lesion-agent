import { Link } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';

const ARCHITECTURE_LAYERS = [
  {
    title: 'Frontend Presentation Layer',
    stack: 'React.js + Vite + Tailwind CSS + React Router + Axios',
    status: 'Foundation Ready',
  },
  {
    title: 'Application Backend API',
    stack: 'Node.js (ESM) + Express.js + Mongoose + Helmet + Rate Limiting',
    status: 'Foundation Ready',
  },
  {
    title: 'Agentic AI Service',
    stack: 'Python + FastAPI + Pydantic (LangGraph, Gemini, OpenCV in later phases)',
    status: 'Foundation Ready',
  },
];

export function HomePage() {
  return (
    <div className="space-y-8">
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-8 shadow-xl">
        <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
          Phase 1 — Project Foundation
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">
          Agentic AI-Based Skin Lesion Analysis &amp; Risk Awareness System
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-slate-300">
          Modular three-tier architecture designed with strict separation of concerns, centralized
          environment validation, HTTP security hardening, and non-blocking service boundaries.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link
            to={ROUTES.STATUS}
            className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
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
