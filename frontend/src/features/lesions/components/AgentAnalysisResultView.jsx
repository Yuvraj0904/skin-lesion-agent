import { SafeEducationalSummary } from './SafeEducationalSummary.jsx';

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

  const report=analysis.finalReport;
  const comparison=analysis.lesionComparison;
  return <section className="panel stack" aria-label="Guided longitudinal analysis report">
    <div className="spread"><h2>Guided review</h2>
      {onDownloadPdf && <button className="btn primary" disabled={isDownloadingPdf} aria-busy={isDownloadingPdf} onClick={onDownloadPdf}>
        {isDownloadingPdf?'Generating PDF...':'Download PDF'}
      </button>}
    </div>
    {pdfError && <div role="alert" className="error">{pdfError}
      {onRecordPdf && <button className="btn" onClick={onRecordPdf}>Download record-only PDF</button>}</div>}
    {pdfSuccess && <p className="notice" role="status">{pdfSuccess}</p>}
    {analysis.completionStatus==='quality_insufficient' && <p role="alert" className="warning">The photo was too unclear for a full review. Try a sharper photograph in even light.</p>}
    {comparison?.reliability==='unreliable' && <p className="warning">The photos could not be aligned reliably. Differences cannot establish biological change.</p>}
    <SafeEducationalSummary text={analysis.agentSummary || report?.educational_summary || ''}/>
    {report?.recommended_next_step && <div className="next"><h3>Next steps</h3><p>{report.recommended_next_step}</p></div>}
    <details className="technical"><summary>Technical details</summary>
      <p>{analysis.historicalRecords?.message}</p>
      <p>{analysis.toolsExecuted?.join(', ')}</p>
      <p>{analysis.warnings?.join(' ')}</p>
      <p>{analysis.missingInformation?.join(' ')}</p>
      <p>{report?.limitations?.join(' ')}</p>
      <p>{analysis.disclaimer}</p>
    </details>
  </section>;
}
