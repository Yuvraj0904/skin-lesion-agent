import { useEffect, useRef, useState } from 'react';
import { formatIsoTimestamp } from '../../../utils/formatters.js';

const button = 'rounded-lg border border-cyan-700 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-900/40 disabled:opacity-50';
const percent = n => (n * 100).toFixed(2) + '%';

export function PredictionPanel({ record, previous, imageUrl, status, api, onSave, onPdf, onExpired, pdfBusy }) {
  const saved = record.mlPredictions || [];
  const [digest, select] = useState('');
  const [raw, setRaw] = useState(false);
  const [opacity, setOpacity] = useState(60);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef(null);
  useEffect(() => () => pending.current?.abort(), []);
  const result = saved.find(p => p.artifact_sha256 === digest) || saved.at(-1);
  const prior = previous?.mlPredictions?.find(p => p.version === result?.version && p.artifact_sha256 === result?.artifact_sha256);
  const calibrated = !raw && result?.calibrated;
  const values = calibrated || result?.raw;
  const baseline = calibrated ? prior?.calibrated : prior?.raw;
  const ranked = values && Object.entries(values).sort((a, b) => b[1] - a[1]);
  const canRun = status?.available && imageUrl && !saved.some(p => p.artifact_sha256 === status.artifact_sha256);

  async function predict() {
    if (pending.current) return;
    const controller = new AbortController();
    pending.current = controller;
    setBusy(true);
    setError('');
    try {
      const data = await api.predictRecord(record.lesionId, record.recordId, controller.signal);
      if (!controller.signal.aborted) {
        onSave(record.recordId, data);
        select(data.artifact_sha256);
        setRaw(false);
      }
    } catch (err) {
      if (controller.signal.aborted) return;
      if (err.statusCode === 401) onExpired('Please sign in again to request model scores.');
      else setError('Could not verify a new result. Retry or refresh model availability.');
    } finally {
      pending.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  if (!result && !canRun && !error) return null;
  return <div className="mt-3 space-y-3 rounded-xl border border-slate-700 bg-slate-950/60 p-4 text-sm">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <strong className="text-slate-100">Research model scores</strong>
      {canRun && <button className={button} type="button" disabled={busy} onClick={predict}>
        {busy ? 'Checking photograph…' : 'Run model'}
      </button>}
    </div>
    {error && <p role="alert" className="text-rose-200">{error}</p>}
    {result && <>
      <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
        <select aria-label="Saved model version" value={result.artifact_sha256}
          className="max-w-full rounded bg-slate-800 p-2" onChange={e => { select(e.target.value); setRaw(false); }}>
          {saved.map(p => <option key={p.artifact_sha256} value={p.artifact_sha256}>
            {p.version} · {p.artifact_sha256.slice(0, 8)}
          </option>)}
        </select>
        <span>{formatIsoTimestamp(result.predictedAt)}</span>
        {result.calibrated && <label><input type="checkbox" checked={raw}
          onChange={e => setRaw(e.target.checked)} /> Show raw scores</label>}
      </div>
      <div className="flex flex-wrap gap-5">
        <div className="min-w-0 flex-1 basis-56 space-y-2">
          <p className="text-xs text-slate-400">{calibrated ? 'Calibrated' : 'Raw'} scores
            {baseline && ' · Previous photograph shown at right'}</p>
          {previous && !baseline && <p className="text-xs text-slate-400">
            {prior ? 'No previous calibrated scores. Select raw scores to compare.'
              : 'No matching model version and artifact for the previous photograph.'}
          </p>}
          {ranked.map(([code, value]) => <div key={code} className="flex items-center gap-2 text-xs tabular-nums">
            <span className="w-8 text-slate-200">{code}</span>
            <div className="h-2 flex-1 overflow-hidden rounded bg-slate-800">
              <div className="h-full rounded bg-cyan-400" style={{ width: percent(value) }} />
            </div>
            <span className="w-16 text-right text-white">{percent(value)}</span>
            {baseline && <span className="w-16 text-right text-slate-400">{percent(baseline[code])}</span>}
          </div>)}
          {result.explanation && (!raw || !result.calibrated) && <p className="text-xs text-slate-300">{result.explanation}</p>}
        </div>
        {result.heatmap && imageUrl ? <figure className="w-full max-w-60 space-y-2">
          <div className="relative overflow-hidden rounded-lg">
            <img src={imageUrl} crossOrigin="use-credentials" alt="Source photograph" className="block h-auto w-full" />
            <img src={'data:image/png;base64,' + result.heatmap} alt="Grad-CAM attribution"
              className="absolute inset-0 h-full w-full" style={{ opacity: opacity / 100 }} />
          </div>
          <figcaption className="text-xs text-slate-300">Grad-CAM · {ranked[0][0]} model attribution</figcaption>
          <label className="block text-xs text-slate-300">Overlay opacity {opacity}%
            <input className="w-full accent-cyan-400" type="range" min="0" max="100"
              value={opacity} onChange={e => setOpacity(Number(e.target.value))} />
          </label>
        </figure> : <p className="text-xs text-slate-400">Grad-CAM unavailable</p>}
      </div>
      <p className="text-xs text-slate-400">Scores and attribution cannot establish a diagnosis, clinical location or biological change.</p>
      {result === saved.at(-1) && <button type="button" className={button} disabled={pdfBusy}
        onClick={() => onPdf(record.recordId)}>Download latest scores PDF</button>}
    </>}
  </div>;
}
