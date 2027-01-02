import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Camera, Plus } from 'lucide-react';
import { useAuth } from '../context/AuthContext.jsx';
import { useAppContext } from '../context/AppContext.jsx';
import { defaultLesionsApi } from '../features/lesions/api/lesionsApi.js';
import { AssessmentList } from '../features/lesions/components/AssessmentList.jsx';

export function DashboardPage() {
  const { user } = useAuth();
  const api = useAppContext().lesionsApi ?? defaultLesionsApi;
  const [records,setRecords] = useState(null);
  const [error,setError] = useState(false);
  const [retry,setRetry] = useState(0);
  useEffect(() => {
    let current = true;
    setError(false);
    Promise.resolve().then(()=>api.listLesions()).then(items => { if (current) setRecords(items); })
      .catch(() => { if (current) setError(true); });
    return () => { current = false; };
  }, [api,retry]);
  return <div className="journal">
    <section className="welcome">
      <div><p className="eyebrow">Your skin journal</p>
        <h1>Welcome{user?.name ? ', '+user.name : ''}</h1>
        <p className="lead">Start with a clear photograph or return to a spot you’re following.</p>
        <Link className="btn primary" to="/lesions?new=1"><Plus/>Start a new assessment</Link>
      </div>
      <img src="/skin-journal.webp" alt="" />
    </section>
    <div className="journal-grid">
      <section className="stack">
        <div className="spread"><h2>Recent activity</h2><Link className="text-link" to="/lesions">View history <ArrowRight size={17}/></Link></div>
        {error ? <div className="error" role="alert">Could not load your assessments. <button onClick={() => setRetry(x=>x+1)} className="underline">Retry</button></div>
          : !records ? <div role="status" className="stack">Loading your journal…<div className="skeleton"/></div>
          : records.length ? <AssessmentList lesions={records.slice(0,3)} api={api}/>
          : <div className="empty"><Camera size={34}/><h3>Your first photograph</h3>
            <p>Once you save an assessment, you can return here to review it and add a follow-up.</p></div>}
      </section>
      <aside className="tips"><p className="eyebrow">Photo guide</p><h2>Consistent light, clear focus.</h2>
        <p>Use daylight without flash. Keep the camera steady, and use the same angle and distance at each follow-up.</p>
        <p>Contact a healthcare professional about a spot that changes or worries you.</p>
      </aside>
    </div>
  </div>;
}
