import { useState } from 'react';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';
import { photoDate } from '../conditions.js';

export function ComparisonResultView({comparison, records=[], apiBaseUrl, onPdf, pdfBusy}) {
  const [opacity, setOpacity] = useState(50);
  const [show, setShow] = useState(false);
  if (!comparison) return null;
  const pair = [comparison.previousRecordId, comparison.currentRecordId].map(id=>records.find(r=>r.recordId===id));
  const results = pair.map(r=>r?.abstained ? null : r?.mlPredictions?.at(-1));
  const maps = results.every(p=>p?.heatmap) && results[0].version===results[1].version &&
    results[0].artifact_sha256===results[1].artifact_sha256;
  const unreliable = comparison.reliability === 'unreliable';
  const diff = comparison.detectedDifferences?.color_difference || {};
  const photos = ['previous','current'];
  return <section className="panel stack" aria-label="Photographic comparison report">
    <div className="spread"><h2>Photograph comparison</h2>
      <button className="btn" disabled={pdfBusy} onClick={()=>onPdf?.(comparison.currentRecordId,comparison.previousRecordId)}>Download comparison report</button>
    </div>
    <div className="pair">{photos.map((key,i)=>{
      const url=resolveAuthorizedAssetUrl(pair[i]?.image?.imageUrl || comparison.artifacts?.[key],apiBaseUrl);
      return <figure key={key}>
        <figcaption>{i?'Current':'Previous'} · {photoDate(pair[i]?.uploadTimestamp)}</figcaption>
        {url ? <div className="photo-layer"><img src={url} crossOrigin="use-credentials" alt={key+' photograph'}/>
          {show && maps && <img alt={key+' attention map'} style={{opacity:opacity/100}} src={'data:image/png;base64,'+results[i].heatmap}/>}</div>
          : <p>Photograph unavailable</p>}
      </figure>;
    })}</div>
    {maps && <div className="actions"><label><input type="checkbox" checked={show} onChange={e=>setShow(e.target.checked)}/> Show attention maps</label>
      {show && <label>Opacity {opacity}% <input type="range" min="0" max="100" value={opacity} onChange={e=>setOpacity(+e.target.value)}/></label>}</div>}
    {unreliable ? <p role="alert" className="warning">The photographs could not be aligned reliably. Try matching the lighting and camera angle.</p> :
      <p>{comparison.reliability==='limited'?'The comparison is limited by photo quality.':'The photographs were aligned for comparison.'}
        {Number.isFinite(diff.global_luminance_delta_l) && ' The measured brightness difference was '+diff.global_luminance_delta_l.toFixed(1)+' units.'}</p>}
    <p>Photographic differences do not confirm biological change.</p>
    <details className="technical"><summary>Technical details</summary>
      <p>Comparison reference {comparison.comparisonId}</p>
      <p>{comparison.reliabilityReasons?.join(' ')}</p>
      <div className="pair">{['aligned','overlay','difference','composite'].filter(k=>comparison.artifacts?.[k]).map(k=>
        <figure key={k}><figcaption>{k}</figcaption><img src={resolveAuthorizedAssetUrl(comparison.artifacts[k],apiBaseUrl)} alt={k} crossOrigin="use-credentials"/></figure>)}</div>
    </details>
  </section>;
}
