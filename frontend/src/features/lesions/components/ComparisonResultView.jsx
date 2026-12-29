import { formatIsoTimestamp } from '../../../utils/formatters.js';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';
import { QualityBadge, ReliabilityBadge } from './ReliabilityBadge.jsx';

function ArtifactPanel({ title, url, alt, caption }) {
  return (
    <figure className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/70">
      <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2">
        <span className="text-xs font-semibold uppercase tracking-wide text-slate-300">
          {title}
        </span>
      </div>
      <div className="flex aspect-video items-center justify-center bg-slate-950 p-2">
        {url ? (
          <img
            src={url}
            alt={alt}
            crossOrigin="use-credentials"
            className="max-h-full max-w-full rounded object-contain"
          />
        ) : (
          <p className="text-center text-xs text-slate-400">Not available</p>
        )}
      </div>
      {caption ? (
        <figcaption className="border-t border-slate-800 px-3 py-2 text-[11px] text-slate-400">
          {caption}
        </figcaption>
      ) : null}
    </figure>
  );
}

function MetricRow({ label, value, unavailableReason }) {
  const isAvailable = value !== null && value !== undefined && value !== '';
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 py-2 text-xs last:border-b-0">
      <span className="text-slate-400">{label}</span>
      {isAvailable ? (
        <span className="font-mono font-medium text-white">{String(value)}</span>
      ) : (
        <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
          {(unavailableReason || 'not assessable').replaceAll('_', ' ')}
        </span>
      )}
    </div>
  );
}

export function ComparisonResultView({ comparison, apiBaseUrl }) {
  if (!comparison) {
    return null;
  }

  const isUnreliable = comparison.reliability === 'unreliable';
  const alignment = comparison.alignment || {};
  const diffs = comparison.detectedDifferences || {};
  const colorDiff = diffs.color_difference || diffs.colorDifference || {};
  const shapeDiff = diffs.shape_boundary_difference || diffs.shapeBoundaryDifference || {};
  const artifacts = comparison.artifacts || {};

  return (
    <section
      aria-label="Photographic comparison report"
      className={`space-y-6 rounded-2xl border p-6 shadow-xl ${
        isUnreliable
          ? 'border-rose-500/50 bg-rose-950/15'
          : comparison.reliability === 'limited'
            ? 'border-amber-500/40 bg-slate-900/70'
            : 'border-emerald-500/40 bg-slate-900/70'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-cyan-400">
            Photographic Comparison Report
          </p>
          <h2 className="mt-1 text-xl font-bold text-white">
            {comparison.previousRecordId} → {comparison.currentRecordId}
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Comparison ID: <span className="font-mono text-slate-300">{comparison.comparisonId}</span>{' '}
            · {formatIsoTimestamp(comparison.comparisonTimestamp)}
          </p>
        </div>

        <div className="flex flex-col items-end gap-1.5">
          <div className="flex items-center gap-2 text-xs text-slate-300">
            <span>Photographic Reliability:</span>
            <ReliabilityBadge reliability={comparison.reliability} />
          </div>
          <span className="text-[11px] text-slate-400">
            Alignment: <strong className="text-slate-200">{alignment.status || 'unknown'}</strong>
          </span>
        </div>
      </div>

      {isUnreliable ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/50 bg-rose-500/15 p-4 text-sm text-rose-100"
        >
          <p className="font-semibold">
            Comparison Unreliable — Not Suitable for Meaningful Visual Review
          </p>
          <p className="mt-1 text-xs text-rose-200/90">
            This comparison did not meet photographic comparability requirements. Do not interpret
            outputs as evidence of change or stability.
          </p>
        </div>
      ) : null}

      {Array.isArray(comparison.reliabilityReasons) && comparison.reliabilityReasons.length > 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
            Reliability Assessment
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-300">
            {comparison.reliabilityReasons.map((reason, i) => (
              <li key={i}>{reason}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ArtifactPanel
          title="Previous Image"
          url={resolveAuthorizedAssetUrl(artifacts.previous, apiBaseUrl)}
          alt="Previous lesion record photograph"
        />
        <ArtifactPanel
          title="Current Image"
          url={resolveAuthorizedAssetUrl(artifacts.current, apiBaseUrl)}
          alt="Current lesion record photograph"
        />
        <ArtifactPanel
          title="Overlay (Aligned)"
          url={resolveAuthorizedAssetUrl(artifacts.overlay, apiBaseUrl)}
          alt="Aligned photographic overlay"
          caption={
            alignment.is_reliable
              ? '50/50 photographic overlay only — not medical change.'
              : 'Overlay omitted because alignment was unreliable or skipped.'
          }
        />
        <ArtifactPanel
          title="Difference Visualization (Lab ΔE)"
          url={resolveAuthorizedAssetUrl(artifacts.difference, apiBaseUrl)}
          alt="Photographic color difference heatmap"
          caption="Photographic difference only — NOT confirmed biological change."
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Image Quality &amp; Alignment
          </h3>
          <div className="mt-3 flex flex-wrap gap-2">
            <QualityBadge status={comparison.previousImageQuality?.overall_status} />
            <QualityBadge status={comparison.currentImageQuality?.overall_status} />
          </div>
          <div className="mt-3">
            <MetricRow label="Alignment status" value={alignment.status} />
            <MetricRow label="Inlier matches" value={alignment.inlier_matches} />
            <MetricRow label="Inlier ratio" value={alignment.inlier_ratio} />
            <MetricRow label="Est. scale ratio" value={alignment.estimated_scale_ratio} />
            <MetricRow
              label="Est. rotation (deg)"
              value={alignment.estimated_rotation_deg}
            />
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Measured Color Differences
          </h3>
          <p className="mt-1 text-[11px] text-slate-400">
            Status: <span className="font-mono text-slate-200">{String(colorDiff.status || 'unavailable').replaceAll('_', ' ')}</span>
          </p>
          <div className="mt-2">
            <MetricRow
              label="Global luminance ΔL*"
              value={colorDiff.global_luminance_delta_l}
            />
            <MetricRow
              label="Compensated mean ΔE"
              value={colorDiff.normalized_difference_mean_delta_e}
              unavailableReason="unavailable"
            />
            <MetricRow
              label="Compensated p95 ΔE"
              value={colorDiff.normalized_difference_p95_delta_e}
              unavailableReason="unavailable"
            />
            <MetricRow
              label="Region mean ΔE"
              value={colorDiff.region_mean_delta_e}
              unavailableReason="not_assessable"
            />
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
            Shape / Boundary (Uncalibrated)
          </h3>
          <p className="mt-1 text-[11px] text-slate-400">
            Status: <span className="font-mono text-slate-200">{String(shapeDiff.status || 'unavailable').replaceAll('_', ' ')}</span>
          </p>
          <div className="mt-2">
            <MetricRow
              label="Circularity Δ"
              value={shapeDiff.circularity_delta}
              unavailableReason="not_assessable"
            />
            <MetricRow
              label="Solidity Δ"
              value={shapeDiff.solidity_delta}
              unavailableReason="not_assessable"
            />
            <MetricRow
              label="Aspect ratio Δ"
              value={shapeDiff.aspect_ratio_delta}
              unavailableReason="not_assessable"
            />
            <MetricRow
              label="Aligned area ratio"
              value={shapeDiff.aligned_area_ratio}
              unavailableReason="not_assessable"
            />
            <MetricRow
              label="Aligned mask IoU"
              value={shapeDiff.mask_iou_after_alignment}
              unavailableReason="not_assessable"
            />
          </div>
        </div>
      </div>

      {Array.isArray(comparison.unavailableMeasurements) &&
      comparison.unavailableMeasurements.length > 0 ? (
        <div className="rounded-xl border border-slate-700 bg-slate-950/50 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-300">
            Unavailable / Not Assessable Measurements
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-400">
            {comparison.unavailableMeasurements.map((item, i) => (
              <li key={i}>{item}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {Array.isArray(comparison.warnings) && comparison.warnings.length > 0 ? (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-200">
            Warnings
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-amber-100/90">
            {comparison.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      ) : null}

      {Array.isArray(comparison.limitations) && comparison.limitations.length > 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Limitations
          </h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs text-slate-400">
            {comparison.limitations.map((lim, i) => (
              <li key={i}>{lim}</li>
            ))}
          </ul>
        </div>
      ) : null}

      <p className="border-t border-slate-800 pt-3 text-[11px] leading-relaxed text-slate-400">
        {comparison.disclaimer}
      </p>
    </section>
  );
}
