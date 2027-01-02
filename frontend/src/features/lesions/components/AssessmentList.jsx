import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowUpRight, Camera } from 'lucide-react';
import { buildLesionDetailRoute } from '../../../constants/routes.js';
import { resolveAuthorizedAssetUrl } from '../api/lesionsApi.js';
import { photoDate } from '../conditions.js';

function Preview({ lesion, api }) {
  const [source, setSource] = useState(null);
  const container = useRef(null);
  useEffect(() => {
    if (!lesion.hasOriginalImage || !api?.getLesionDetails) return;
    const controller = new AbortController();
    const load = async () => {
      try {
        const { records } = await api.getLesionDetails(lesion.lesionId, { signal: controller.signal });
        const latest = records?.at(-1)?.image;
        if (!controller.signal.aborted && latest?.imageAvailable)
          setSource(resolveAuthorizedAssetUrl(latest.imageUrl));
      } catch { if (!controller.signal.aborted) setSource(null); }
    };
    const observer = typeof IntersectionObserver === 'function' && new IntersectionObserver(entries => {
      if (entries.some(e => e.isIntersecting)) { observer.disconnect(); load(); }
    });
    if (observer) observer.observe(container.current);
    else load();
    return () => { controller.abort(); observer?.disconnect?.(); };
  }, [api, lesion.lesionId, lesion.latestUploadTimestamp, lesion.hasOriginalImage]);
  return <div ref={container} className="preview">
    {source ? <img src={source} crossOrigin="use-credentials" loading="lazy" alt="" onError={() => setSource(null)}/>
      : <Camera size={28} aria-hidden="true"/>}
  </div>;
}

export function AssessmentList({ lesions, api }) {
  return <section aria-label="Tracked lesions" className="assessment-list">
    {lesions.map(lesion => <article key={lesion.lesionId}>
      <Preview lesion={lesion} api={api}/>
      <div>
        <p className="caption">{photoDate(lesion.latestUploadTimestamp || lesion.uploadTimestamp)}</p>
        <h3>{lesion.name}</h3>
        {lesion.description && <p className="line-clamp-2">{lesion.description}</p>}
        <p className="caption">{lesion.recordCount || 0} {lesion.recordCount === 1 ? "photograph" : "photographs"} · {lesion.comparisonCount || 0} {lesion.comparisonCount === 1 ? "comparison" : "comparisons"}</p>
      </div>
      <Link to={buildLesionDetailRoute(lesion.lesionId)} className="text-link">Open assessment <ArrowUpRight size={18}/></Link>
    </article>)}
  </section>;
}
