import { useEffect, useState } from 'react';
import { PredictionPanel } from './PredictionPanel.jsx';
import { formatIsoTimestamp } from '../../../utils/formatters.js';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';
import { QualityBadge, ReliabilityBadge } from './ReliabilityBadge.jsx';

export function LesionTimeline({
  lesionId,
  records = [],
  comparisons = [],
  selectedPreviousId,
  selectedCurrentId,
  onSelectPrevious,
  onSelectCurrent,
  apiBaseUrl, api, onSave, onPdf, onExpired, pdfBusy,
}) {
  const [model, setModel] = useState(null);
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    if (!api?.modelStatus) return;
    const controller = new AbortController();
    setModel(null);
    api.modelStatus(controller.signal).then(data => {
      if (!controller.signal.aborted) setModel(data);
    }).catch(err => {
      if (controller.signal.aborted) return;
      if (err.statusCode === 401) onExpired('Please sign in again.');
      setModel({ available: false, failed: true });
    });
    return () => controller.abort();
  }, [api, refresh, onExpired]);
  if (!records.length) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-8 text-center">
        <p className="text-sm font-medium text-slate-200">No photographs uploaded yet</p>
        <p className="mt-1 text-xs text-slate-400">
          Add a photograph to start the timeline. Add a second one to compare them side by side.
        </p>
      </div>
    );
  }

  return (
    <>
    {api?.modelStatus && <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-300">
      <span className="min-w-0 break-words" role="status">{model?.failed
        ? 'Could not check the research model. Refresh to retry. Saved results remain accessible.'
        : !model ? 'Checking research model…' : model.available
        ? 'Research model available · ' + model.version : 'Research model unavailable. Saved results remain accessible.'}</span>
      <button type="button" disabled={!model} className="py-2 text-cyan-300 disabled:opacity-60" onClick={() => setRefresh(n => n + 1)}>Refresh model status</button>
    </div>}
    <ol className="relative space-y-4 border-l border-slate-800 pl-6" aria-label="Lesion upload timeline">
      {records.map((record, index) => {
        const imageUrl =
          record.image?.imageAvailable !== false
            ? resolveAuthorizedAssetUrl(record.image?.imageUrl, apiBaseUrl)
            : null;
        const isPrev = selectedPreviousId === record.recordId;
        const isCurr = selectedCurrentId === record.recordId;
        const qualityStatus = record.imageQuality?.overall_status || null;
        const featureReliability = record.analysisResults?.overall_reliability || null;
        const relatedComparisons = comparisons.filter(
          (c) => c.previousRecordId === record.recordId || c.currentRecordId === record.recordId,
        );

        return (
          <li
            key={record.recordId}
            className={`relative rounded-2xl border p-4 transition ${
              isPrev
                ? 'border-amber-500/60 bg-amber-500/5'
                : isCurr
                  ? 'border-cyan-500/60 bg-cyan-500/5'
                  : 'border-slate-800 bg-slate-900/60'
            }`}
          >
            <span
              className="absolute -left-[31px] top-6 h-3 w-3 rounded-full border-2 border-slate-950 bg-cyan-400"
              aria-hidden="true"
            />

            <div className="flex flex-col gap-4 sm:flex-row">
              <div className="h-28 w-28 shrink-0 overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                {imageUrl ? (
                  <img
                    src={imageUrl}
                    alt={`Upload ${index + 1} for lesion ${lesionId}`}
                    crossOrigin="use-credentials"
                    className="h-full w-full object-cover"
                    loading="lazy"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center p-2 text-center text-xs text-slate-400">
                    Image unavailable
                  </div>
                )}
              </div>

              <div className="min-w-0 flex-1 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-white">
                      {formatIsoTimestamp(record.uploadTimestamp)}
                    </span>
                    {record.isOriginal ? (
                      <span className="rounded-full border border-slate-700 bg-slate-800 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-300">
                        Original
                      </span>
                    ) : null}
                    <span className="rounded border border-slate-800 bg-slate-950 px-1.5 py-0.5 font-mono text-[11px] text-slate-400">
                      {record.recordId}
                    </span>
                  </div>
                  <QualityBadge status={qualityStatus} />
                </div>

                <p className="text-xs text-slate-400">
                  Belongs to lesion <span className="font-mono text-slate-300">{lesionId}</span>
                  {record.image?.width && record.image?.height
                    ? ` · ${record.image.width}×${record.image.height}px`
                    : ''}
                </p>

                {record.notes ? (
                  <p className="text-sm text-slate-200">{record.notes}</p>
                ) : null}

                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                  <span>
                    Analysis:{' '}
                    <span className="text-slate-200">
                      {featureReliability
                        ? `Computational features (${featureReliability === 'experimental_computed' ? 'experimental' : String(featureReliability).replaceAll('_', ' ')})`
                        : 'Pending / unavailable'}
                    </span>
                  </span>
                  {relatedComparisons.length > 0 ? (
                    <span className="inline-flex items-center gap-1.5">
                      · Latest comparison:
                      <ReliabilityBadge reliability={relatedComparisons[0].reliability} />
                    </span>
                  ) : null}
                </div>

                <PredictionPanel record={record} previous={records[index - 1]} imageUrl={imageUrl}
                  status={model} api={api} onSave={onSave} onExpired={onExpired} onPdf={onPdf} pdfBusy={pdfBusy} />

                {records.length >= 2 ? (
                  <div className="flex flex-wrap gap-2 pt-2">
                    <button
                      type="button"
                      onClick={() => onSelectPrevious(record.recordId)}
                      aria-pressed={isPrev}
                      className={`rounded-lg border px-3 py-1 text-xs font-medium transition ${
                        isPrev
                          ? 'border-amber-400 bg-amber-500/20 text-amber-200'
                          : 'border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      {isPrev ? 'Selected as Previous' : 'Select as Previous'}
                    </button>
                    <button
                      type="button"
                      onClick={() => onSelectCurrent(record.recordId)}
                      aria-pressed={isCurr}
                      className={`rounded-lg border px-3 py-1 text-xs font-medium transition ${
                        isCurr
                          ? 'border-cyan-400 bg-cyan-500/20 text-cyan-200'
                          : 'border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-700'
                      }`}
                    >
                      {isCurr ? 'Selected as Current' : 'Select as Current'}
                    </button>
                  </div>
                ) : null}
              </div>
            </div>
          </li>
        );
      })}
    </ol>
    </>
  );
}
