import { formatIsoTimestamp } from '../../../utils/formatters.js';
import { QualityBadge, ReliabilityBadge } from './ReliabilityBadge.jsx';
import { SafeEducationalSummary } from './SafeEducationalSummary.jsx';

const COMPLETION_STYLES = Object.freeze({
  completed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  completed_with_warnings: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  quality_insufficient: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  incomplete_max_iterations: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  failed: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
});

function formatStatusLabel(value) {
  return String(value || 'unknown').replaceAll('_', ' ');
}

export function AgentAnalysisResultView({
  analysis,
  onDownloadPdf = null,
  onRecordPdf = null,
  isDownloadingPdf = false,
  pdfError = '',
  pdfSuccess = '',
}) {
  if (!analysis) {
    return null;
  }

  const completionStatus = analysis.completionStatus || 'completed_with_warnings';
  const badgeStyle = COMPLETION_STYLES[completionStatus] || COMPLETION_STYLES.completed_with_warnings;

  const history = analysis.historicalRecords || null;
  const comparison = analysis.lesionComparison || null;
  const safety = analysis.safetyValidation || null;
  const report = analysis.finalReport || null;
  const alignment = comparison?.longitudinal_details?.alignment || null;

  const isComparisonUnavailable =
    !comparison ||
    comparison.status === 'unavailable' ||
    comparison.status === 'blocked' ||
    comparison.status === 'error';
  const isComparisonUnreliable =
    comparison?.status === 'available' && comparison?.reliability === 'unreliable';

  const summaryText = analysis.agentSummary || report?.educational_summary || '';

  const warnings = Array.isArray(analysis.warnings) ? analysis.warnings : [];
  const missingItems = Array.from(
    new Set([
      ...(Array.isArray(analysis.missingInformation) ? analysis.missingInformation : []),
      ...(Array.isArray(report?.unavailable_or_failed_items)
        ? report.unavailable_or_failed_items
        : []),
    ]),
  );
  const limitations = Array.from(
    new Set([
      ...(Array.isArray(report?.limitations) ? report.limitations : []),
      ...(Array.isArray(comparison?.limitations) ? comparison.limitations : []),
    ]),
  );
  const toolsExecuted = Array.isArray(analysis.toolsExecuted) ? analysis.toolsExecuted : [];

  return (
    <section
      aria-label="Guided longitudinal analysis report"
      className="space-y-6 rounded-2xl border border-indigo-500/40 bg-slate-900/75 p-6 shadow-xl"
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-indigo-300">
            Guided Longitudinal Analysis Report
          </p>
          <h2 className="mt-1 text-xl font-bold text-white">
            {analysis.previousRecordId} → {analysis.currentRecordId}
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Lesion: <span className="font-mono text-slate-300">{analysis.lesionId}</span>
            {analysis.analyzedAt ? ` · ${formatIsoTimestamp(analysis.analyzedAt)}` : ''}
          </p>
        </div>

        <div className="flex flex-col items-end gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ${badgeStyle}`}
          >
            {formatStatusLabel(completionStatus)}
          </span>
          <div className="flex flex-wrap items-center justify-end gap-2">
            <QualityBadge status={analysis.imageQuality?.overall_status} />
            {safety ? (
              <span
                className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                  safety.passed
                    ? 'border-emerald-500/30 bg-emerald-500/15 text-emerald-300'
                    : 'border-amber-500/30 bg-amber-500/15 text-amber-200'
                }`}
              >
                Safety: {safety.passed ? 'Passed' : 'Review Required'}
              </span>
            ) : null}
          </div>
          {onDownloadPdf ? (
            <button
              type="button"
              onClick={onDownloadPdf}
              disabled={isDownloadingPdf}
              aria-busy={isDownloadingPdf}
              className="mt-1 inline-flex items-center gap-2 rounded-xl border border-indigo-400/50 bg-indigo-600/90 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {isDownloadingPdf ? 'Generating PDF...' : 'Download PDF'}
            </button>
          ) : null}
        </div>
      </div>

      {pdfError ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-100"
        >
          {pdfError}
          {onRecordPdf && <button type="button" className="mt-3 block rounded-lg border border-rose-400/50 px-3 py-2 font-medium text-white"
            onClick={onRecordPdf} disabled={isDownloadingPdf}>Download record-only PDF</button>}
        </div>
      ) : null}

      {pdfSuccess ? (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-100"
        >
          {pdfSuccess}
        </div>
      ) : null}

      {completionStatus === 'quality_insufficient' ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/50 bg-rose-500/10 p-4 text-sm text-rose-100"
        >
          <p className="font-semibold">
            Analysis Limited — Current Image Quality Insufficient
          </p>
          <p className="mt-1 text-xs text-rose-200/90">
            Downstream visual feature extraction and longitudinal comparison were blocked to avoid
            unreliable outputs. Capture a clearer, evenly lit image and retry if needed.
          </p>
        </div>
      ) : null}

      <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
          Educational Summary
        </h3>
        <SafeEducationalSummary text={summaryText} />
        {report?.recommended_next_step ? (
          <p className="mt-3 border-t border-slate-800 pt-3 text-xs text-slate-300">
            <strong className="text-slate-200">Recommended Next Step:</strong>{' '}
            {report.recommended_next_step}
          </p>
        ) : null}
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              Authorized Historical Context
            </h3>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium capitalize text-slate-300">
              {history ? formatStatusLabel(history.status) : 'unavailable'}
            </span>
          </div>
          <p className="mt-2 text-xs text-slate-400">
            {history?.message || 'Historical context was not retrieved for this analysis.'}
          </p>
          {history?.rejected_count > 0 ? (
            <p className="mt-2 text-xs text-amber-200">
              {history.rejected_count} record(s) excluded by ownership or lesion-ID checks.
            </p>
          ) : null}
          {Array.isArray(history?.records) && history.records.length > 0 ? (
            <ul className="mt-3 space-y-2">
              {history.records.map((rec) => (
                <li
                  key={rec.record_id}
                  className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono text-slate-200">{rec.record_id}</span>
                    <span className="text-slate-400">{formatIsoTimestamp(rec.recorded_at)}</span>
                  </div>
                  {rec.summary ? <p className="mt-1 text-slate-300">{rec.summary}</p> : null}
                  <div className="mt-1.5 flex flex-wrap gap-2 text-[11px] text-slate-400">
                    {rec.quality_status ? <span>Quality: {rec.quality_status}</span> : null}
                    <span>{rec.image_available ? 'Image available' : 'Image unavailable'}</span>
                  </div>
                </li>
              ))}
            </ul>
          ) : null}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
              Longitudinal Comparison Findings
            </h3>
            {isComparisonUnavailable ? (
              <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-medium capitalize text-slate-300">
                {comparison ? `Comparison ${formatStatusLabel(comparison.status)}` : 'unavailable'}
              </span>
            ) : comparison.reliability ? (
              <ReliabilityBadge reliability={comparison.reliability} />
            ) : null}
          </div>

          {isComparisonUnavailable ? (
            <div className="mt-2 rounded-lg border border-slate-700 bg-slate-900/70 p-3 text-xs text-slate-300">
              <p className="font-semibold text-slate-200">Comparison Unavailable</p>
              <p className="mt-1 text-slate-400">
                {comparison?.message ||
                  'Longitudinal image comparison could not be completed for this request.'}
              </p>
            </div>
          ) : isComparisonUnreliable ? (
            <div
              role="alert"
              className="mt-2 rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-100"
            >
              <p className="font-semibold">
                Comparison Unreliable — Not Suitable for Visual Trend Review
              </p>
              <p className="mt-1 text-rose-200/90">{comparison.message}</p>
            </div>
          ) : (
            <p className="mt-2 text-xs text-slate-300">{comparison.message}</p>
          )}

          {alignment ? (
            <dl className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-800 pt-3 text-xs">
              <div>
                <dt className="text-slate-400">Alignment status</dt>
                <dd className="font-mono text-slate-200">{alignment.status || 'unknown'}</dd>
              </div>
              <div>
                <dt className="text-slate-400">Inlier matches</dt>
                <dd className="font-mono text-slate-200">
                  {alignment.inlier_matches ?? 'N/A'}
                </dd>
              </div>
            </dl>
          ) : null}
        </div>
      </div>

      {safety && Array.isArray(safety.rejected_claims) && safety.rejected_claims.length > 0 ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4"
        >
          <h3 className="text-xs font-semibold uppercase tracking-wide text-rose-200">
            Safety Filter Interventions
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-rose-100">
            {safety.rejected_claims.map((claim, i) => (
              <li key={i}>{claim}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {missingItems.length > 0 ? (
        <div className="rounded-xl border border-slate-700 bg-slate-950/50 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
            Unavailable or Missing Information
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-400">
            {missingItems.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {warnings.length > 0 ? (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-200">
            Warnings
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-amber-100/90">
            {warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {limitations.length > 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Limitations
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-400">
            {limitations.map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {toolsExecuted.length > 0 ? (
        <p className="text-[11px] text-slate-400">
          Steps executed:{' '}
          <span className="font-mono text-slate-300">{toolsExecuted.join(', ')}</span>
        </p>
      ) : null}

      <p className="border-t border-slate-800 pt-3 text-[11px] leading-relaxed text-slate-400">
        {analysis.disclaimer}
      </p>
    </section>
  );
}
