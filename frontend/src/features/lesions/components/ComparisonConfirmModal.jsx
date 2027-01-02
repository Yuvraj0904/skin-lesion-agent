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
        const controls = panel.querySelectorAll('button:not([disabled]), input:not([disabled])');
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
      className="modal-bg"
      role="presentation"
    >
      <div
        ref={dialog}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="modal panel"
      >
        <div className="flex items-start justify-between gap-4">
          <div>
            <p className="caption">
              Review your selection
            </p>
            <h2 id={titleId}>
              Compare two photographs
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={isComparing}
            className="btn"
          >
            Close
          </button>
        </div>

        <p className="caption">
          {lesion?.name}
        </p>

        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="photo-pair">
            <p className="caption">Previous photograph</p>

            <p className="caption">
              {formatIsoTimestamp(previousRecord.uploadTimestamp)}
            </p>
            <div className="frame">
              {prevUrl ? (
                <img
                  src={prevUrl}
                  alt="Previous photograph"
                  crossOrigin="use-credentials"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="caption">
                  Image unavailable
                </div>
              )}
            </div>
          </div>

          <div className="photo-pair">
            <p className="caption">Current photograph</p>

            <p className="caption">
              {formatIsoTimestamp(currentRecord.uploadTimestamp)}
            </p>
            <div className="frame">
              {currUrl ? (
                <img
                  src={currUrl}
                  alt="Current photograph"
                  crossOrigin="use-credentials"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="caption">
                  Image unavailable
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="notice mt-4">
          {isAnalyzeMode ? 'Guided analysis uses the photographs and saved history to explain what can be compared.' : 'Lighting and camera angle can affect the comparison.'}
          {' '}Photographic differences do not establish biological change.
        </div>

        <label
          htmlFor={checkboxId}
          className="confirm-check"
        >
          <input
            id={checkboxId}
            type="checkbox"
            checked={confirmed}
            onChange={(e) => setConfirmed(e.target.checked)}
            className="mt-1 h-5 w-5"
          />
          <span>
            I confirm that both photos show the{' '}
            <strong>same spot</strong>, and understand that differences in the photos may reflect lighting or angle.
          </span>
        </label>

        {errorMessage ? (
          <div
            role="alert"
            className="error"
          >
            {errorMessage}
          </div>
        ) : null}

        <div className="mt-5 flex flex-wrap justify-end gap-3">
          <button
            type="button"
            onClick={onClose}
            disabled={isComparing}
            className="btn"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={() => onConfirm({ confirmSameLesion: true })}
            disabled={!confirmed || isComparing}
            className="btn primary"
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
