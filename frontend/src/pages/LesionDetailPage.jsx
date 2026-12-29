import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAppContext } from '../context/AppContext.jsx';
import { useAuth } from '../context/AuthContext.jsx';
import { defaultLesionsApi } from '../features/lesions/api/lesionsApi.js';
import { AgentAnalysisResultView } from '../features/lesions/components/AgentAnalysisResultView.jsx';
import { ComparisonConfirmModal } from '../features/lesions/components/ComparisonConfirmModal.jsx';
import { ComparisonResultView } from '../features/lesions/components/ComparisonResultView.jsx';
import { AddRecordForm } from '../features/lesions/components/LesionForms.jsx';
import { LesionTimeline } from '../features/lesions/components/LesionTimeline.jsx';
import { ReliabilityBadge } from '../features/lesions/components/ReliabilityBadge.jsx';
import { formatIsoTimestamp } from '../utils/formatters.js';

export function LesionDetailPage({ lesionsApi: propLesionsApi, apiBaseUrl }) {
  const { lesionId } = useParams();
  const { lesionsApi: ctxLesionsApi } = useAppContext();
  const { handleSessionExpired } = useAuth();
  const lesionsApi = propLesionsApi ?? ctxLesionsApi ?? defaultLesionsApi;

  const [details, setDetails] = useState(null);
  const [status, setStatus] = useState('loading');
  const [errorMessage, setErrorMessage] = useState('');
  const [notice, setNotice] = useState('');
  const [isUploading, setIsUploading] = useState(false);

  const [selectedPreviousId, setSelectedPreviousId] = useState('');
  const [selectedCurrentId, setSelectedCurrentId] = useState('');
  const [confirmModalOpen, setConfirmModalOpen] = useState(false);
  const [confirmModalMode, setConfirmModalMode] = useState('compare');
  const [isComparing, setIsComparing] = useState(false);
  const [compareError, setCompareError] = useState('');
  const [activeComparison, setActiveComparison] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState('');
  const [activeAnalysis, setActiveAnalysis] = useState(null);
  const [isDownloadingPdf, setIsDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState('');
  const [offerRecordPdf, setOfferRecordPdf] = useState(false);
  const [pdfSuccess, setPdfSuccess] = useState('');

  // Generation tokens & AbortControllers prevent stale async responses across A -> B -> A races (H5 / L2).
  const loadEpochRef = useRef(0);
  const uploadEpochRef = useRef(0);
  const compareEpochRef = useRef(0);
  const analysisEpochRef = useRef(0);
  const pdfEpochRef = useRef(0);
  const activeLesionIdRef = useRef(lesionId);
  const mountedRef = useRef(true);
  const uploadInFlightRef = useRef(false);
  const compareInFlightRef = useRef(false);
  const analyzeInFlightRef = useRef(false);
  const pdfInFlightRef = useRef(false);
  const detailsAbortRef = useRef(null);
  const uploadAbortRef = useRef(null);
  const compareAbortRef = useRef(null);
  const analyzeAbortRef = useRef(null);
  const pdfAbortRef = useRef(null);

  const isAbortError = (error) =>
    error?.name === 'AbortError' || error?.name === 'CanceledError' || error?.code === 'ERR_CANCELED';

  const abortPendingRequests = useCallback(() => {
    detailsAbortRef.current?.abort();
    detailsAbortRef.current = null;
    uploadAbortRef.current?.abort();
    uploadAbortRef.current = null;
    compareAbortRef.current?.abort();
    compareAbortRef.current = null;
    analyzeAbortRef.current?.abort();
    analyzeAbortRef.current = null;
    pdfAbortRef.current?.abort();
    pdfAbortRef.current = null;
  }, []);

  const resetLesionState = useCallback(() => {
    abortPendingRequests();
    loadEpochRef.current += 1;
    uploadEpochRef.current += 1;
    compareEpochRef.current += 1;
    analysisEpochRef.current += 1;
    pdfEpochRef.current += 1;
    uploadInFlightRef.current = false;
    compareInFlightRef.current = false;
    analyzeInFlightRef.current = false;
    pdfInFlightRef.current = false;
    setDetails(null);
    setActiveComparison(null);
    setActiveAnalysis(null);
    setSelectedPreviousId('');
    setSelectedCurrentId('');
    setConfirmModalOpen(false);
    setConfirmModalMode('compare');
    setIsUploading(false);
    setIsComparing(false);
    setIsAnalyzing(false);
    setIsDownloadingPdf(false);
    setCompareError('');
    setAnalyzeError('');
    setPdfError('');
    setPdfSuccess('');
    setNotice('');
    setErrorMessage('');
  }, [abortPendingRequests]);

  const loadDetails = useCallback(async () => {
    if (!lesionId) return;
    detailsAbortRef.current?.abort();
    const controller = new AbortController();
    detailsAbortRef.current = controller;

    const requestEpoch = loadEpochRef.current + 1;
    loadEpochRef.current = requestEpoch;

    setStatus('loading');
    setErrorMessage('');
    try {
      const data = await lesionsApi.getLesionDetails(lesionId, { signal: controller.signal });
      if (
        !mountedRef.current ||
        loadEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== lesionId
      ) {
        return;
      }
      setDetails(data);
      const lesionComparisons = Array.isArray(data?.comparisons) ? data.comparisons : [];
      // Initialize strictly from the currently loaded lesion's own comparison history (H5).
      setActiveComparison(lesionComparisons.length > 0 ? lesionComparisons[0] : null);
      setStatus('ready');
    } catch (error) {
      if (
        isAbortError(error) ||
        !mountedRef.current ||
        loadEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== lesionId
      ) {
        return;
      }
      if (error?.statusCode === 401) {
        handleSessionExpired('Your session has expired. Please sign in again.');
      }
      setErrorMessage(error?.message || 'Unable to load lesion details.');
      setStatus('error');
    } finally {
      if (detailsAbortRef.current === controller) {
        detailsAbortRef.current = null;
      }
    }
  }, [handleSessionExpired, lesionId, lesionsApi]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortPendingRequests();
      loadEpochRef.current += 1;
      uploadEpochRef.current += 1;
      compareEpochRef.current += 1;
      analysisEpochRef.current += 1;
    };
  }, [abortPendingRequests]);

  useEffect(() => {
    activeLesionIdRef.current = lesionId;
    resetLesionState();
    loadDetails();
  }, [lesionId, loadDetails, resetLesionState]);

  async function handleAddRecord({ imageFile, notes }) {
    if (uploadInFlightRef.current) {
      return false;
    }
    uploadAbortRef.current?.abort();
    const controller = new AbortController();
    uploadAbortRef.current = controller;

    const targetLesionId = lesionId;
    const requestEpoch = uploadEpochRef.current + 1;
    uploadEpochRef.current = requestEpoch;
    uploadInFlightRef.current = true;
    const isUploadActive = () =>
      mountedRef.current &&
      uploadEpochRef.current === requestEpoch &&
      activeLesionIdRef.current === targetLesionId;

    setIsUploading(true);
    setNotice('');
    try {
      const result = await lesionsApi.addImageRecord(
        targetLesionId,
        { imageFile, notes },
        { signal: controller.signal },
      );
      if (!isUploadActive()) {
        return false;
      }
      if (!result?.record || typeof result.record !== 'object' || Array.isArray(result.record)) {
        throw new Error(
          'Upload did not return a saved image record. Please refresh lesion history to verify.',
        );
      }
      setDetails((prev) =>
        prev?.lesion?.lesionId === targetLesionId
          ? {
              ...prev,
              lesion: result.lesion ?? prev.lesion,
              records: [...(prev.records || []), result.record],
            }
          : prev,
      );
      const warnSuffix =
        Array.isArray(result?.warnings) && result.warnings.length > 0
          ? ` Note: ${result.warnings.join(' ')}`
          : '';
      setNotice(`New historical photograph saved.${warnSuffix}`);
      return true;
    } catch (error) {
      if (isAbortError(error) || !isUploadActive()) {
        return false;
      }
      if (error?.statusCode === 401) {
        handleSessionExpired('Your session has expired. Please sign in again.');
        return false;
      }
      throw error;
    } finally {
      if (uploadAbortRef.current === controller) {
        uploadAbortRef.current = null;
      }
      if (uploadEpochRef.current === requestEpoch) {
        uploadInFlightRef.current = false;
      }
      if (isUploadActive()) {
        setIsUploading(false);
      }
    }
  }

  function handleSelectPrevious(recordId) {
    setSelectedPreviousId((prev) => (prev === recordId ? '' : recordId));
    if (selectedCurrentId === recordId) {
      setSelectedCurrentId('');
    }
    setCompareError('');
  }

  function handleSelectCurrent(recordId) {
    setSelectedCurrentId((prev) => (prev === recordId ? '' : recordId));
    if (selectedPreviousId === recordId) {
      setSelectedPreviousId('');
    }
    setCompareError('');
  }

  function handleSwapSelection() {
    setSelectedPreviousId(selectedCurrentId);
    setSelectedCurrentId(selectedPreviousId);
    setCompareError('');
  }

  async function handleConfirmCompare({ confirmSameLesion }) {
    if (compareInFlightRef.current) {
      return;
    }
    compareAbortRef.current?.abort();
    const controller = new AbortController();
    compareAbortRef.current = controller;

    const targetLesionId = lesionId;
    const requestEpoch = compareEpochRef.current + 1;
    compareEpochRef.current = requestEpoch;
    compareInFlightRef.current = true;
    setIsComparing(true);
    setCompareError('');
    try {
      const comparison = await lesionsApi.requestComparison(
        targetLesionId,
        {
          previousRecordId: selectedPreviousId,
          currentRecordId: selectedCurrentId,
          confirmSameLesion,
        },
        { signal: controller.signal },
      );
      if (
        !mountedRef.current ||
        compareEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      setActiveComparison(comparison);
      setDetails((prev) =>
        prev?.lesion?.lesionId === targetLesionId
          ? {
              ...prev,
              comparisons: [comparison, ...(prev.comparisons || [])],
            }
          : prev,
      );
      setConfirmModalOpen(false);
      setNotice(
        comparison?.reliability === 'unreliable'
          ? 'Comparison completed with unreliable photographic reliability. Review the warnings carefully.'
          : 'Photographic comparison report generated.',
      );
    } catch (error) {
      if (
        isAbortError(error) ||
        !mountedRef.current ||
        compareEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      if (error?.statusCode === 401) {
        handleSessionExpired('Your session has expired. Please sign in again to continue.');
        setCompareError('Your session has expired. Please sign in again to continue.');
      } else {
        setCompareError(error?.message || 'Unable to run photographic comparison.');
      }
    } finally {
      if (compareAbortRef.current === controller) {
        compareAbortRef.current = null;
      }
      if (compareEpochRef.current === requestEpoch) {
        compareInFlightRef.current = false;
      }
      if (
        mountedRef.current &&
        compareEpochRef.current === requestEpoch &&
        activeLesionIdRef.current === targetLesionId
      ) {
        setIsComparing(false);
      }
    }
  }

  async function handleConfirmAnalyze({ confirmSameLesion }) {
    if (analyzeInFlightRef.current) {
      return;
    }
    analyzeAbortRef.current?.abort();
    const controller = new AbortController();
    analyzeAbortRef.current = controller;

    const targetLesionId = lesionId;
    const requestEpoch = analysisEpochRef.current + 1;
    analysisEpochRef.current = requestEpoch;
    analyzeInFlightRef.current = true;
    setIsAnalyzing(true);
    setAnalyzeError('');
    try {
      const analysis = await lesionsApi.requestAgentAnalysis(
        targetLesionId,
        selectedCurrentId,
        {
          previousRecordId: selectedPreviousId,
          confirmSameLesion,
        },
        { signal: controller.signal },
      );
      if (
        !mountedRef.current ||
        analysisEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      setActiveAnalysis(analysis);
      setPdfError('');
      setPdfSuccess('');
      setConfirmModalOpen(false);
      setNotice(
        analysis?.completionStatus === 'quality_insufficient'
          ? 'Guided analysis completed with limited findings due to insufficient image quality.'
          : 'Guided longitudinal analysis report generated.',
      );
    } catch (error) {
      if (
        isAbortError(error) ||
        !mountedRef.current ||
        analysisEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      if (error?.statusCode === 401) {
        handleSessionExpired('Your session has expired. Please sign in again to run guided analysis.');
        setAnalyzeError('Your session has expired. Please sign in again to run guided analysis.');
      } else {
        setAnalyzeError(error?.message || 'Unable to run guided analysis.');
      }
    } finally {
      if (analyzeAbortRef.current === controller) {
        analyzeAbortRef.current = null;
      }
      if (analysisEpochRef.current === requestEpoch) {
        analyzeInFlightRef.current = false;
      }
      if (
        mountedRef.current &&
        analysisEpochRef.current === requestEpoch &&
        activeLesionIdRef.current === targetLesionId
      ) {
        setIsAnalyzing(false);
      }
    }
  }

  async function handleDownloadReportPdf(recordId, previousRecordId) {
    const recordOnly = typeof recordId === 'string';
    const analysis = recordOnly ? { currentRecordId: recordId, previousRecordId } : visibleAnalysis;
    if (!analysis || pdfInFlightRef.current) {
      return;
    }
    pdfAbortRef.current?.abort();
    const controller = new AbortController();
    pdfAbortRef.current = controller;

    const targetLesionId = lesionId;
    const requestEpoch = pdfEpochRef.current + 1;
    pdfEpochRef.current = requestEpoch;
    pdfInFlightRef.current = true;
    setIsDownloadingPdf(true);
    setOfferRecordPdf(false);
    setPdfError('');
    setPdfSuccess('');

    try {
      const reportPayload = {
        previousRecordId: analysis.previousRecordId || undefined,
        // Guided analysis IDs are transient. Express resolves the latest saved
        // comparison for the authenticated user's exact record pair.
        educationalExplanation:
          analysis.finalReport?.educational_summary || analysis.agentSummary || '',
        recommendedNextStep: analysis.finalReport?.recommended_next_step || undefined,
        completionStatus: analysis.completionStatus || undefined,
        analysisTimestamp: analysis.analyzedAt || undefined,
        warnings: Array.isArray(analysis.warnings) ? analysis.warnings : [],
        limitations: Array.isArray(analysis.finalReport?.limitations)
          ? analysis.finalReport.limitations
          : [],
        missingInformation: Array.isArray(analysis.missingInformation)
          ? analysis.missingInformation
          : [],
      };
      const { blob, filename } = await lesionsApi.downloadReportPdf(
        targetLesionId,
        analysis.currentRecordId,
        reportPayload,
        { signal: controller.signal },
      );
      if (
        !mountedRef.current ||
        pdfEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = objectUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      setPdfSuccess(recordOnly ? 'Record PDF downloaded without the guided narrative.' : `PDF report downloaded (${filename}).`);
    } catch (error) {
      if (
        isAbortError(error) ||
        !mountedRef.current ||
        pdfEpochRef.current !== requestEpoch ||
        activeLesionIdRef.current !== targetLesionId
      ) {
        return;
      }
      if (error?.statusCode === 401) {
        handleSessionExpired('Your session has expired. Please sign in again to download reports.');
        setPdfError('Your session has expired. Please sign in again to download reports.');
      } else if (!recordOnly && error?.code === 'REPORT_SAFETY_REJECTED') {
        setOfferRecordPdf(true);
        setPdfError('The guided text did not pass the PDF safety check. You can request a separate report using only stored records.');
      } else {
        setPdfError(error?.message || 'Unable to generate PDF report. Please try again.');
      }
    } finally {
      if (pdfAbortRef.current === controller) {
        pdfAbortRef.current = null;
      }
      if (pdfEpochRef.current === requestEpoch) {
        pdfInFlightRef.current = false;
      }
      if (
        mountedRef.current &&
        pdfEpochRef.current === requestEpoch &&
        activeLesionIdRef.current === targetLesionId
      ) {
        setIsDownloadingPdf(false);
      }
    }
  }

  if (status === 'loading') {
    return (
      <div
        role="status"
        className="rounded-2xl border border-slate-800 bg-slate-900/60 p-10 text-center text-sm text-slate-300"
      >
        Loading lesion details...
      </div>
    );
  }

  if (status === 'error' || !details?.lesion || details.lesion.lesionId !== lesionId) {
    return (
      <div role="alert" className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-8 text-center">
        <h1 className="text-xl font-semibold text-white">Lesion Unavailable</h1>
        <p className="mt-2 text-sm text-rose-200">{errorMessage || 'Lesion record was not found.'}</p>
        <div className="mt-5 flex justify-center gap-3">
          <button
            type="button"
            onClick={loadDetails}
            className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-100 hover:bg-slate-700"
          >
            Retry
          </button>
          <Link
            to={ROUTES.LESIONS}
            className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400"
          >
            Back to Lesion History
          </Link>
        </div>
      </div>
    );
  }

  const { lesion, records = [], comparisons = [] } = details;
  const previousRecord = records.find((r) => r.recordId === selectedPreviousId) || null;
  const currentRecord = records.find((r) => r.recordId === selectedCurrentId) || null;

  const prevTime = previousRecord?.uploadTimestamp
    ? new Date(previousRecord.uploadTimestamp).getTime()
    : null;
  const currTime = currentRecord?.uploadTimestamp
    ? new Date(currentRecord.uploadTimestamp).getTime()
    : null;
  const isReversedOrder = Boolean(
    prevTime !== null &&
      currTime !== null &&
      Number.isFinite(prevTime) &&
      Number.isFinite(currTime) &&
      prevTime > currTime,
  );

  const canOpenCompare = Boolean(
    previousRecord &&
      currentRecord &&
      previousRecord.recordId !== currentRecord.recordId &&
      !isReversedOrder,
  );

  const visibleComparison =
    activeComparison && activeComparison.lesionId === lesion.lesionId ? activeComparison : null;
  const visibleAnalysis =
    activeAnalysis && activeAnalysis.lesionId === lesion.lesionId ? activeAnalysis : null;

  return (
    <div className="space-y-8">
      <div>
        <Link
          to={ROUTES.LESIONS}
          className="text-xs font-medium text-cyan-300 hover:text-cyan-200"
        >
          ← Back to Lesion History
        </Link>
      </div>

      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-7 shadow-xl">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="font-mono text-xs text-cyan-400">{lesion.lesionId}</p>
            <h1 className="mt-1 text-3xl font-bold tracking-tight text-white">{lesion.name}</h1>
            {lesion.description ? (
              <p className="mt-2 max-w-2xl text-sm text-slate-300">{lesion.description}</p>
            ) : null}
          </div>

          <dl className="flex flex-wrap gap-5 rounded-xl border border-slate-800 bg-slate-950/60 px-4 py-3 text-xs">
            <div>
              <dt className="text-slate-400">Photographs</dt>
              <dd className="text-lg font-bold text-white">{records.length}</dd>
            </div>
            <div>
              <dt className="text-slate-400">Comparisons</dt>
              <dd className="text-lg font-bold text-white">{comparisons.length}</dd>
            </div>
          </dl>
        </div>
      </section>

      {notice ? (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200"
        >
          {notice}
        </div>
      ) : null}

      <AddRecordForm key={lesion.lesionId} onSubmit={handleAddRecord} isSubmitting={isUploading} />

      <section className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-xl font-semibold text-white">Chronological Upload Timeline</h2>
            <p className="mt-1 text-xs text-slate-400">
              All entries below belong to <span className="font-mono text-slate-200">{lesion.lesionId}</span>.
              Select one Previous and one Current photograph to review and explicitly confirm before comparing.
            </p>
          </div>

          {records.length >= 2 ? (
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={!canOpenCompare || isComparing || isAnalyzing}
                onClick={() => {
                  setAnalyzeError('');
                  setConfirmModalMode('analyze');
                  setConfirmModalOpen(true);
                }}
                className="rounded-xl border border-indigo-400/50 bg-indigo-500/20 px-4 py-2 text-sm font-semibold text-indigo-100 transition hover:bg-indigo-500/30 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {isAnalyzing ? 'Analyzing...' : 'Run Guided Analysis'}
              </button>
              <button
                type="button"
                disabled={!canOpenCompare || isComparing || isAnalyzing}
                onClick={() => {
                  setCompareError('');
                  setConfirmModalMode('compare');
                  setConfirmModalOpen(true);
                }}
                className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Review &amp; Compare Selected
              </button>
            </div>
          ) : null}
        </div>

        {isReversedOrder ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-100"
          >
            <span>
              The selected Previous photograph is newer than the selected Current photograph. Swap
              them to preserve chronological order before comparing.
            </span>
            <button
              type="button"
              onClick={handleSwapSelection}
              className="rounded-lg border border-amber-400/50 bg-amber-500/20 px-3 py-1 font-semibold text-amber-100 hover:bg-amber-500/30"
            >
              Swap Previous &amp; Current
            </button>
          </div>
        ) : null}

        {pdfError && !visibleAnalysis && <p role="alert" className="text-rose-200">{pdfError}</p>}
        <LesionTimeline
          key={lesion.lesionId}
          api={lesionsApi}
          onExpired={handleSessionExpired}
          onPdf={handleDownloadReportPdf}
          pdfBusy={isDownloadingPdf}
          onSave={(id, prediction) => setDetails(current => {
            if (current?.lesion.lesionId !== lesion.lesionId) return current;
            return { ...current, records: current.records.map(r => {
              if (r.recordId !== id) return r;
              const history = r.mlPredictions || [];
              return history.some(p => p.artifact_sha256 === prediction.artifact_sha256)
                ? r : { ...r, mlPredictions: [...history, prediction] };
            }) };
          })}
          lesionId={lesion.lesionId}
          records={records}
          comparisons={comparisons}
          selectedPreviousId={selectedPreviousId}
          selectedCurrentId={selectedCurrentId}
          onSelectPrevious={handleSelectPrevious}
          onSelectCurrent={handleSelectCurrent}
          apiBaseUrl={apiBaseUrl}
        />
      </section>

      {comparisons.length > 0 ? (
        <section className="space-y-4">
          <h2 className="text-xl font-semibold text-white">Comparison History</h2>
          <div className="flex flex-wrap gap-2">
            {comparisons.map((cmp) => {
              const isSelected = visibleComparison?.comparisonId === cmp.comparisonId;
              return (
                <button
                  key={cmp.comparisonId}
                  type="button"
                  onClick={() => setActiveComparison(cmp)}
                  aria-pressed={isSelected}
                  className={`flex max-w-full flex-wrap items-center gap-2 rounded-xl border px-3 py-2 text-xs transition ${
                    isSelected
                      ? 'border-cyan-400 bg-cyan-500/15 text-white'
                      : 'border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700'
                  }`}
                >
                  <span className="font-mono">{cmp.comparisonId}</span>
                  <span className="text-slate-400">
                    ({formatIsoTimestamp(cmp.comparisonTimestamp)})
                  </span>
                  <ReliabilityBadge reliability={cmp.reliability} />
                </button>
              );
            })}
          </div>
        </section>
      ) : null}

      {visibleAnalysis ? (
        <AgentAnalysisResultView
          analysis={visibleAnalysis}
          onDownloadPdf={handleDownloadReportPdf}
          onRecordPdf={offerRecordPdf ? () => handleDownloadReportPdf(
            visibleAnalysis.currentRecordId, visibleAnalysis.previousRecordId,
          ) : null}
          isDownloadingPdf={isDownloadingPdf}
          pdfError={pdfError}
          pdfSuccess={pdfSuccess}
        />
      ) : null}

      {visibleComparison ? (
        <ComparisonResultView comparison={visibleComparison} apiBaseUrl={apiBaseUrl} />
      ) : null}

      {confirmModalOpen ? (
        <ComparisonConfirmModal
          lesion={lesion}
          previousRecord={previousRecord}
          currentRecord={currentRecord}
          mode={confirmModalMode}
          isComparing={confirmModalMode === 'analyze' ? isAnalyzing : isComparing}
          errorMessage={confirmModalMode === 'analyze' ? analyzeError : compareError}
          onConfirm={confirmModalMode === 'analyze' ? handleConfirmAnalyze : handleConfirmCompare}
          onClose={() => setConfirmModalOpen(false)}
          apiBaseUrl={apiBaseUrl}
        />
      ) : null}
    </div>
  );
}
