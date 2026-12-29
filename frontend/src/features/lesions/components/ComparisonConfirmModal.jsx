import { useEffect, useId, useRef, useState } from 'react';
import { formatIsoTimestamp } from '../../../utils/formatters.js';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';

export function ComparisonConfirmModal({
  lesion,
  previousRecord,
  currentRecord,
  mode = 'compare',
  isComparing,
  errorMessage,
  onConfirm,
  onClose,
  apiBaseUrl,
}) {
  const isAnalyzeMode = mode === 'analyze';
  const titleId = useId();
  const checkboxId = useId();
  const [confirmed, setConfirmed] = useState(false);
  const dialog = useRef(null);

  useEffect(() => {
    const panel = dialog.current;
    if (!panel) return;
    const opener = document.activeElement;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    panel.focus();
    return () => {
      document.body.style.overflow = overflow;
      opener?.focus?.({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    setConfirmed(false);
  }, [previousRecord?.recordId, currentRecord?.recordId]);

  useEffect(() => {
    function onKeyDown(event) {
      if (event.key === 'Tab' && dialog.current) {
        const panel = dialog.current;
        const controls = panel.querySelectorAll('button:enabled, input:enabled');
        const first = controls[0] || panel;
        const last = controls[controls.length - 1] || panel;
        const active = document.activeElement;
        if (!panel.contains(active) || active === panel || active === (event.shiftKey ? first : last)) {
          event.preventDefault();
          (event.shiftKey ? last : first).focus();
        }
      }
      if (event.key === 'Escape' && !isComparing) {
        onClose();
      }
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isComparing, onClose]);

  if (!previousRecord || !currentRecord) {
    return null;
  }

  const prevUrl =
    previousRecord.image?.imageAvailable !== false
      ? resolveAuthorizedAssetUrl(previousRecord.image?.imageUrl, apiBaseUrl)
      : null;
  const currUrl =
    currentRecord.image?.imageAvailable !== false
      ? resolveAuthorizedAssetUrl(currentRecord.image?.imageUrl, apiBaseUrl)
      : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 p-4 backdrop-blur-sm"
      role="presentation"
    >
      <div
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="max-h-[calc(100dvh-2rem)] w-full max-w-2xl overflow-y-auto overscroll-contain rounded-2xl border border-slate-700 bg-slate-900 p-4 shadow-2xl sm:p-6"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="text-xs font-semibold uppercase tracking-widest text-amber-400">
              Explicit Confirmation Required
            </p>
            <h2 id={titleId} className="mt-1 text-xl font-bold text-white">
              Confirm Same Physical Lesion
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={isComparing}
            className="rounded-lg px-2 py-1 text-sm text-slate-400 hover:bg-slate-800 hover:text-white disabled:opacity-50"
          >
            Close
          </button>
        </div>

        <p className="mt-3 text-sm text-slate-300">
          Lesion: <span className="font-semibold text-white">{lesion?.name}</span>{' '}
          <span className="font-mono text-xs text-slate-400">({lesion?.lesionId})</span>
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="rounded-xl border border-amber-500/40 bg-slate-950/70 p-3">
            <p className="text-xs font-semibold uppercase text-amber-300">Previous Record</p>
            <p className="mt-1 font-mono text-xs text-slate-300">{previousRecord.recordId}</p>
            <p className="text-xs text-slate-400">
              {formatIsoTimestamp(previousRecord.uploadTimestamp)}
            </p>
            <div className="mt-2 aspect-video overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
              {prevUrl ? (
                <img
                  src={prevUrl}
                  alt={`Previous record ${previousRecord.recordId}`}
                  crossOrigin="use-credentials"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-slate-400">
                  Image unavailable
                </div>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-cyan-500/40 bg-slate-950/70 p-3">
            <p className="text-xs font-semibold uppercase text-cyan-300">Current Record</p>
            <p className="mt-1 font-mono text-xs text-slate-300">{currentRecord.recordId}</p>
            <p className="text-xs text-slate-400">
              {formatIsoTimestamp(currentRecord.uploadTimestamp)}
            </p>
            <div className="mt-2 aspect-video overflow-hidden rounded-lg border border-slate-800 bg-slate-950">
              {currUrl ? (
                <img
                  src={currUrl}
                  alt={`Current record ${currentRecord.recordId}`}
                  crossOrigin="use-credentials"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-slate-400">
                  Image unavailable
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs leading-relaxed text-amber-100">
          {isAnalyzeMode ? (
            <>
              <strong>Educational Notice:</strong> Guided analysis reviews image quality,
              authorized lesion history, photographic comparison, and safety validation to produce
              an educational summary. It is <strong>not</strong> a medical diagnosis and does{' '}
              <strong>not</strong> establish biological change, lesion growth, shrinkage, or cancer.
            </>
          ) : (
            <>
              <strong>Educational Notice:</strong> OpenCV comparison highlights photographic
              differences only (lighting, framing, color, and uncalibrated pixel geometry). It does{' '}
              <strong>not</strong> establish biological change, lesion growth, shrinkage, or cancer,
              and alignment success does not prove two images show the same spot.
            </>
          )}
        </div>

        <label
          htmlFor={checkboxId}
          className="mt-4 flex cursor-pointer items-start gap-3 rounded-xl border border-slate-700 bg-slate-950/60 p-3 text-sm text-slate-200"
        >
          <input
            id={checkboxId}
            type="checkbox"
            checked={confirmed}
            onChange={(e) => setConfirmed(e.target.checked)}
            className="mt-0.5 h-4 w-4 accent-cyan-500"
          />
          <span>
            I explicitly confirm that both selected photographs show the{' '}
            <strong>same physical skin lesion</strong>, and I understand photographic differences
            do not confirm biological or medical change.
          </span>
        </label>

        {errorMessage ? (
          <div
            role="alert"
            className="mt-4 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200"
          >
            {errorMessage}
          </div>
        ) : null}

        <div className="mt-5 flex flex-wrap justify-end gap-3">
          <button
            type="button"
            onClick={onClose}
            disabled={isComparing}
            className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-sm font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={() => onConfirm({ confirmSameLesion: true })}
            disabled={!confirmed || isComparing}
            className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isAnalyzeMode
              ? isComparing
                ? 'Analyzing...'
                : 'Confirm & Run Guided Analysis'
              : isComparing
                ? 'Comparing...'
                : 'Confirm & Compare Images'}
          </button>
        </div>
      </div>
    </div>
  );
}
