import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Camera, Plus, Search } from 'lucide-react';
import { AssessmentList } from '../features/lesions/components/AssessmentList.jsx';
import { useAppContext } from '../context/AppContext.jsx';
import { defaultLesionsApi } from '../features/lesions/api/lesionsApi.js';
import { CreateLesionForm } from '../features/lesions/components/LesionForms.jsx';

export function LesionsPage({ lesionsApi: propLesionsApi }) {
  const { lesionsApi: ctxLesionsApi } = useAppContext();
  const lesionsApi = propLesionsApi ?? ctxLesionsApi ?? defaultLesionsApi;

  const [lesions, setLesions] = useState([]);
  const [status, setStatus] = useState('loading');
  const [errorMessage, setErrorMessage] = useState('');
  const [params, setParams] = useSearchParams();
  const showCreateForm = params.has('new');
  const setShowCreateForm = value => setParams(value ? { new:'1' } : {}, { replace:true });
  const [query,setQuery] = useState('');
  const [isCreating, setIsCreating] = useState(false);
  const [notice, setNotice] = useState('');

  const loadLesions = useCallback(async () => {
    setStatus('loading');
    setErrorMessage('');
    try {
      const items = await lesionsApi.listLesions();
      setLesions(Array.isArray(items) ? items : []);
      setStatus('ready');
    } catch (error) {
      setErrorMessage(error?.statusCode === 429 ? 'Too many requests. Try again in a few minutes.' : 'Your history could not be loaded.');
      setStatus('error');
    }
  }, [lesionsApi]);

  useEffect(() => {
    loadLesions();
  }, [loadLesions]);

  async function handleCreateLesion(payload) {
    setIsCreating(true);
    setNotice('');
    try {
      const result = await lesionsApi.createLesion(payload);
      if (result?.lesion) {
        setLesions((prev) => [result.lesion, ...prev]);
      } else {
        await loadLesions();
      }
      setShowCreateForm(false);
      setStatus('ready');
      const warnSuffix =
        Array.isArray(result?.warnings) && result.warnings.length > 0
          ? ` Note: ${result.warnings.join(' ')}`
          : '';
      setNotice(`Assessment saved.${warnSuffix}`);
    } finally {
      setIsCreating(false);
    }
  }

  const matching = lesions.filter(item => item.name.toLowerCase().includes(query.trim().toLowerCase()));
  return <div className="stack journal">
    <div className="spread">
      <div><p className="eyebrow">Your skin journal</p><h1>{showCreateForm ? 'New assessment' : 'Assessment history'}</h1>
        <p>{showCreateForm ? 'Add a photograph and a name you’ll remember.' : 'Your most recent photographs appear first.'}</p>
      </div>
      {!showCreateForm && <button className="btn primary" onClick={() => setShowCreateForm(true)}>
        <Plus/>New assessment</button>}
    </div>
    {notice && <div role="status" className="notice">{notice}</div>}
    {showCreateForm ? <CreateLesionForm onSubmit={handleCreateLesion} isSubmitting={isCreating}
      onCancel={() => setShowCreateForm(false)}/>
      : status === 'loading' ? <div className="stack" role="status">Loading your history…<div className="skeleton"/></div>
      : status === 'error' ? <div className="error" role="alert">{errorMessage} <button className="text-link" onClick={loadLesions}>Retry</button></div>
      : !lesions.length ? <div className="empty"><Camera size={38}/><h2>Your journal is empty</h2>
        <p>Save your first assessment to start a photo history.</p>
        <button className="btn" onClick={() => setShowCreateForm(true)}>Create first assessment</button>
      </div> : <>
        <label className="search-field"><Search size={18}/><input type="search" className="search"
          placeholder="Search by assessment name" aria-label="Search by assessment name" value={query}
          onChange={e => setQuery(e.target.value)}/></label>
        {matching.length ? <AssessmentList lesions={matching} api={lesionsApi}/> :
          <div className="empty"><h2>No matches</h2><button className="btn" onClick={() => setQuery('')}>Clear search</button></div>}
      </>}
  </div>;
}
