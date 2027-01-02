import { useEffect, useState } from 'react';
import { PredictionPanel } from './PredictionPanel.jsx';
import { photoDate } from '../conditions.js';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';
import { QualityBadge } from './ReliabilityBadge.jsx';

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
  if (!records.length) return <div className="empty"><h2>No photographs yet</h2>
    <p>Add a photograph to begin your history.</p></div>;
  return <>
    {api?.modelStatus && !model?.available && <div className="spread notice">
      <span role="status">{model?.failed ? 'Could not check the research model. Refresh to retry.'
        : !model ? 'Checking model availability…' : 'Research model unavailable. Saved results remain accessible.'}</span>
      <button className="text-link" disabled={!model} onClick={()=>setRefresh(n=>n+1)}>Refresh model status</button>
    </div>}
    <ol aria-label="Lesion upload timeline" className="timeline">
      {records.map((record,index) => {
        const url = record.image?.imageAvailable !== false && resolveAuthorizedAssetUrl(record.image?.imageUrl,apiBaseUrl);
        const latest = index === records.length-1;
        const prev = selectedPreviousId===record.recordId, current = selectedCurrentId===record.recordId;
        return <li key={record.recordId} className="panel entry">
          <div className="spread"><h3>{record.isOriginal ? 'Original photograph' : 'Follow-up photograph'} · {photoDate(record.uploadTimestamp)}</h3>
            <QualityBadge status={record.imageQuality?.overall_status}/></div>
          <div className="entry-grid">
            <div className="stack">
              {url ? <img className="original" src={url} crossOrigin="use-credentials" alt={record.isOriginal?'Original photograph':'Follow-up photograph'}/>
                : <p className="warning">Photograph unavailable</p>}
              {record.notes && <p className="note">{record.notes}</p>}
              {record.imageQuality?.overall_status === 'poor' && <p className="warning">Poor lighting or focus can limit this assessment. Consider taking a clearer photograph.</p>}
              {records.length>1 && <div className="actions">
                <button className="btn" aria-pressed={prev} onClick={()=>onSelectPrevious(record.recordId)}>{prev?'Selected as Previous':'Select as Previous'}</button>
                <button className="btn" aria-pressed={current} onClick={()=>onSelectCurrent(record.recordId)}>{current?'Selected as Current':'Select as Current'}</button>
              </div>}
            </div>
            <details className="assessment-details" open={latest || records.length===1}>
              <summary>{latest?'Latest assessment':'View assessment'}</summary>
              <PredictionPanel record={record} previous={records[index-1]} imageUrl={url}
                status={model} api={api} onSave={onSave} onPdf={onPdf} onExpired={onExpired} pdfBusy={pdfBusy}/>
            </details>
          </div>
        </li>;
      })}
    </ol>
  </>;
}
