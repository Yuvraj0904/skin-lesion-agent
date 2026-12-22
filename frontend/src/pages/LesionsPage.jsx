import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { buildLesionDetailRoute } from '../constants/routes.js';
import { useAppContext } from '../context/AppContext.jsx';
import { defaultLesionsApi } from '../features/lesions/api/lesionsApi.js';
import { CreateLesionForm } from '../features/lesions/components/LesionForms.jsx';
import { QualityBadge } from '../features/lesions/components/ReliabilityBadge.jsx';
import { formatIsoTimestamp } from '../utils/formatters.js';

export function LesionsPage({ lesionsApi: propLesionsApi }) {
  const { lesionsApi: ctxLesionsApi } = useAppContext();
  const lesionsApi = propLesionsApi ?? ctxLesionsApi ?? defaultLesionsApi;

  const [lesions, setLesions] = useState([]);
  const [status, setStatus] = useState('loading');
  const [errorMessage, setErrorMessage] = useState('');
  const [showCreateForm, setShowCreateForm] = useState(false);
  const [isCreating, setIsCreating] = useState(false);
  const [notice, setNotice] = useState('');

  const loadLesions = useCallback(async () => {
    setStatus('loading');
    setErrorMessage('');
    try {
      const items = await lesionsApi.listLesions();
      setLesions(Array.isArray(items) ? items : []);
      setStatus('ready');
    } catch (error) {
      setErrorMessage(error?.message || 'Unable to load your lesion records.');
      setStatus('error');
    }
  }, [lesionsApi]);

  useEffect(() => {
    loadLesions();
  }, [loadLesions]);

  async function handleCreateLesion(payload) {
    setIsCreating(true);
    setNotice('');
    try {
      const result = await lesionsApi.createLesion(payload);
      if (result?.lesion) {
        setLesions((prev) => [result.lesion, ...prev]);
      } else {
        await loadLesions();
      }
      setShowCreateForm(false);
      setStatus('ready');
      const warnSuffix =
        Array.isArray(result?.warnings) && result.warnings.length > 0
          ? ` Note: ${result.warnings.join(' ')}`
          : '';
      setNotice(`Lesion record created.${warnSuffix}`);
    } finally {
      setIsCreating(false);
    }
  }

  return (
    <div className="space-y-8">
      <section className="flex flex-wrap items-start justify-between gap-4 rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-7 shadow-xl">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
            Longitudinal Tracking
          </p>
          <h1 className="mt-2 text-3xl font-bold tracking-tight text-white">Lesion History</h1>
          <p className="mt-2 max-w-2xl text-sm text-slate-300">
            Maintain individual lesion records, upload timestamped photographs over time, and run
            explicitly confirmed photographic comparisons. Educational awareness use only — not a
            diagnostic tool.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowCreateForm((v) => !v)}
          className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
        >
          {showCreateForm ? 'Close Form' : 'New Lesion Record'}
        </button>
      </section>

      {notice ? (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200"
        >
          {notice}
        </div>
      ) : null}

      {showCreateForm ? (
        <CreateLesionForm
          onSubmit={handleCreateLesion}
          isSubmitting={isCreating}
          onCancel={() => setShowCreateForm(false)}
        />
      ) : null}

      {status === 'loading' ? (
        <div
          role="status"
          className="rounded-2xl border border-slate-800 bg-slate-900/60 p-10 text-center text-sm text-slate-300"
        >
          Loading lesion records...
        </div>
      ) : status === 'error' ? (
        <div
          role="alert"
          className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-center"
        >
          <p className="text-sm font-semibold text-rose-200">{errorMessage}</p>
          <button
            type="button"
            onClick={loadLesions}
            className="mt-4 rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-100 hover:bg-slate-700"
          >
            Retry
          </button>
        </div>
      ) : lesions.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-12 text-center">
          <h2 className="text-lg font-semibold text-white">No Lesion Records Yet</h2>
          <p className="mx-auto mt-2 max-w-md text-sm text-slate-400">
            Create your first lesion record to begin organizing photographs over time. Each record
            stays private to your authenticated account.
          </p>
          {!showCreateForm ? (
            <button
              type="button"
              onClick={() => setShowCreateForm(true)}
              className="mt-5 rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400"
            >
              Create First Lesion
            </button>
          ) : null}
        </div>
      ) : (
        <section
          aria-label="Tracked lesions"
          className="grid grid-cols-1 gap-4 md:grid-cols-2"
        >
          {lesions.map((lesion) => (
            <article
              key={lesion.lesionId}
              className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg transition hover:border-cyan-500/40"
            >
              <div>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <h2 className="text-lg font-semibold text-white">{lesion.name}</h2>
                  <QualityBadge status={lesion.imageQuality?.overall_status || null} />
                </div>
                <p className="mt-1 font-mono text-xs text-slate-400">{lesion.lesionId}</p>
                {lesion.description ? (
                  <p className="mt-2 line-clamp-2 text-sm text-slate-300">{lesion.description}</p>
                ) : null}
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-4">
                <dl className="flex flex-wrap gap-4 text-xs text-slate-400">
                  <div>
                    <dt>Records</dt>
                    <dd className="font-semibold text-white">{lesion.recordCount ?? 0}</dd>
                  </div>
                  <div>
                    <dt>Comparisons</dt>
                    <dd className="font-semibold text-white">{lesion.comparisonCount ?? 0}</dd>
                  </div>
                  <div>
                    <dt>Latest Upload</dt>
                    <dd className="font-medium text-slate-200">
                      {formatIsoTimestamp(lesion.latestUploadTimestamp || lesion.uploadTimestamp)}
                    </dd>
                  </div>
                </dl>

                <Link
                  to={buildLesionDetailRoute(lesion.lesionId)}
                  className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-500/25"
                >
                  Open Lesion
                </Link>
              </div>
            </article>
          ))}
        </section>
      )}
    </div>
  );
}
