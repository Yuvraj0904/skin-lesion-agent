import { useEffect, useRef, useState } from 'react';
import { conditionNames, photoDate } from '../conditions.js';

const percent = n => (n * 100).toFixed(1) + '%';

export function PredictionPanel({ record, previous, imageUrl, status, api, onSave, onPdf, onExpired, pdfBusy }) {
  const features = record.analysisResults;
  const saved = record.abstained ? [] : record.mlPredictions || [];
  const [digest, select] = useState('');
  const [raw, setRaw] = useState(false);
  const [opacity, setOpacity] = useState(60);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef(null);
  useEffect(() => () => pending.current?.abort(), []);
  const result = saved.find(p => p.artifact_sha256 === digest) || saved.at(-1);
  const prior = !previous?.abstained && previous?.mlPredictions?.find(p => p.version === result?.version && p.artifact_sha256 === result?.artifact_sha256);
  const calibrated = !raw && result?.calibrated;
  const values = calibrated || result?.raw;
  const baseline = calibrated ? prior?.calibrated : prior?.raw;
  const ranked = values && Object.entries(values).sort((a, b) => b[1] - a[1]);
  const uniqueLead = ranked && ranked[0][1] > ranked[1][1];
  const canRun = !record.abstained && status?.available && imageUrl && !saved.some(p => p.artifact_sha256 === status.artifact_sha256);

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
      else if (err.statusCode === 429) setError('Too many requests. Wait a few minutes and try again.');
      else setError('Could not verify a new result. Retry or refresh model availability.');
    } finally {
      pending.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return <div className="findings">
    <div className="spread"><h3>AI model findings</h3>
      {canRun && <button type="button" className="btn primary" disabled={busy} onClick={predict}>
        {busy ? 'Checking photograph…' : 'Run assessment'}
      </button>}
    </div>
    {error && <p role="alert" className="error">{error}</p>}
    {record.abstained && <p className="warning">The model could not assess this photograph. Try a clearer photo.</p>}
    {!result && !record.abstained && <p>{canRun ? 'Check this photo against six supported categories.' : 'No model scores available for this photograph.'}</p>}
    {result && <>
      <p className="caption">{calibrated ? 'Calibrated' : 'Raw, uncalibrated'} scores. These are not disease probabilities.</p>
      {baseline && <p className="caption">Previous photograph shown at right</p>}
      {previous && !baseline && <p className="caption">{prior ? 'No previous calibrated scores. Select raw scores to compare.' : 'No matching model version and artifact for the previous photograph.'}</p>}
      <div className="score-list">
        {ranked.map(([code,value]) => <div className="score" key={code}>
          <span>{conditionNames[code]}</span><strong>{percent(value)}</strong>
          {baseline && <span className="caption">{percent(baseline[code])}</span>}
          <span className="bar"><span style={{width:percent(value)}}/></span>
        </div>)}
      </div>
      <p className="caption">The model covers only six categories. It cannot reliably recognize other conditions.</p>
      {result.explanation && !raw && <p>{result.explanation}</p>}
      {result.heatmap && imageUrl && uniqueLead ? <figure className="attention">
        <figcaption>Model attention map</figcaption>
        <div className="photo-layer">
          <img src={imageUrl} crossOrigin="use-credentials" alt="Original photograph"/>
          <img src={'data:image/png;base64,' + result.heatmap} alt="Model attention map" style={{opacity:opacity/100}}/>
        </div>
        <label>Map opacity {opacity}%<input type="range" min="0" max="100"
          value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/></label>
        <p className="caption">This shows where the model focused. It does not identify a medical finding.</p>
      </figure> : <p className="caption">{uniqueLead ? 'Attention map unavailable' : 'Attention map withheld because the highest scores are tied.'}</p>}
    </>}
    <div className="next"><h3>Next steps</h3><p>Keep a dated photo for comparison. If the spot changes or concerns you, speak with a healthcare professional.</p></div>
    {onPdf && (!result || result === saved.at(-1)) && <button className="btn" disabled={pdfBusy}
      onClick={()=>onPdf(record.recordId)}>{pdfBusy ? 'Preparing report…' : 'Download report'}</button>}
    <details className="technical"><summary>Technical details</summary>
      <dl className="facts"><dt>Record</dt><dd>{record.recordId}</dd><dt>Assessment</dt><dd>{record.lesionId}</dd>
        <dt>Features</dt><dd>{features?.overall_reliability || 'Unavailable'}</dd>
        <dt>Segmentation</dt><dd>{features?.segmentation?.status || 'Unavailable'}</dd>
        {features?.segmentation?.method && <><dt>Method</dt><dd>{features.segmentation.method}</dd></>}
        {Number.isFinite(features?.border?.contour_area_px2) && <><dt>Image area</dt><dd>{features.border.contour_area_px2.toFixed(1)} px²</dd></>}
        {Number.isFinite(features?.asymmetry?.combined_asymmetry_index) && <><dt>Asymmetry index</dt><dd>{features.asymmetry.combined_asymmetry_index.toFixed(3)}</dd></>}
        {Number.isFinite(record.imageQuality?.blur?.laplacian_variance) && <><dt>Focus measure</dt><dd>{record.imageQuality.blur.laplacian_variance.toFixed(1)}</dd></>}
        {result && <><dt>Model version</dt><dd>{result.version}</dd><dt>Metadata SHA-256</dt><dd>{result.artifact_sha256}</dd>
          <dt>Image SHA-256</dt><dd>{result.image_sha256}</dd><dt>Predicted</dt><dd>{photoDate(result.predictedAt)}</dd></>}
      </dl>
      {result && <div className="field"><label>Saved model version
        <select aria-label="Saved model version" value={result.artifact_sha256}
          onChange={e=>{select(e.target.value);setRaw(false)}}>
          {saved.map(p=><option key={p.artifact_sha256} value={p.artifact_sha256}>{p.version} · {p.artifact_sha256.slice(0,8)}</option>)}
        </select></label>
        {result.calibrated && <label><input type="checkbox" checked={raw} onChange={e=>setRaw(e.target.checked)}/> Show raw scores</label>}
      </div>}
    </details>
  </div>;
}
