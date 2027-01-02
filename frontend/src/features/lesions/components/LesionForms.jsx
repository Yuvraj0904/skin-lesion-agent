import { useEffect, useId, useRef, useState } from 'react';
import { Camera, ImagePlus, Trash2 } from 'lucide-react';
import { validateImageFileClient } from '../api/lesionsApi.js';

function PhotoPicker({ file, update, disabled, initial }) {
  const id = useId();
  const input = useRef(null);
  const [preview,setPreview] = useState('');
  const [drag,setDrag] = useState(false);
  useEffect(() => {
    if (!file || !URL.createObjectURL) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return <div className="picker">
    <div className={drag ? 'drop active' : 'drop'}
      onDragOver={e => { e.preventDefault(); if (!disabled) setDrag(true); }}
      onDragLeave={() => setDrag(false)}
      onDrop={e => { e.preventDefault(); setDrag(false);
        if (!disabled && e.dataTransfer.files.length) update(e.dataTransfer.files[0]);
      }}>
      <input id={id} ref={input} type="file" className="sr-only" disabled={disabled}
        accept="image/jpeg,image/png,image/webp" aria-label={initial ? 'Initial Photograph' : 'Photograph *'}
        onChange={e => { const next = e.target.files?.[0]; if (next) update(next); e.target.value=''; }}/>
      {file ? <>
        {preview && <img src={preview} alt="Selected photograph preview"/>}
        <p className="caption">{file.name}</p>
        <div className="actions">
          <button type="button" className="btn" disabled={disabled} onClick={() => input.current.click()}>Replace</button>
          <button type="button" className="text-link" disabled={disabled} onClick={() => update(null)}><Trash2 size={16}/>Remove</button>
        </div>
      </> : <>
        <ImagePlus size={36} strokeWidth={1.5}/>
        <h3>Drop a photograph here</h3>
        <button type="button" className="btn" disabled={disabled} onClick={() => input.current.click()}>Choose photo</button>
        <p className="caption">JPEG, PNG or WebP · Up to 10 MB</p>
      </>}
    </div>
    <p className="photo-tip"><Camera size={19}/>Use even light, avoid filters and keep the spot in focus.</p>
  </div>;
}

function AssessmentForm({ onSubmit, isSubmitting, onCancel, initial }) {
  const [file,setFile] = useState(null);
  const [name,setName] = useState('');
  const [description,setDescription] = useState('');
  const [notes,setNotes] = useState('');
  const [error,setError] = useState('');
  const id = useId();
  function choose(next) {
    const problem = next && validateImageFileClient(next);
    setError(problem || '');
    if (!problem) setFile(next);
  }
  async function submit(e) {
    e.preventDefault();
    if (isSubmitting) return;
    if (initial && !file && notes.trim()) {
      setError('Choose a photograph to save your photo note, or clear the note to save without a photo.');
      return;
    }
    const problem = initial && !name.trim() ? 'Please enter a name for this assessment.'
      : !initial || file ? validateImageFileClient(file) : null;
    if (problem) { setError(problem); return; }
    setError('');
    try {
      const result = await onSubmit(initial
        ? { name:name.trim(), description:description.trim(), notes:notes.trim(), imageFile:file }
        : { imageFile:file, notes:notes.trim() });
      if (result === true) { setFile(null); setNotes(''); }
    } catch (err) { setError(err?.message || 'Could not save the photograph. Please try again.'); }
  }
  return <form className="panel assessment-form" onSubmit={submit} noValidate aria-busy={isSubmitting}>
    <PhotoPicker file={file} update={choose} disabled={isSubmitting} initial={initial}/>
    <div className="stack">
      <h2>{initial ? 'About this spot' : 'Follow-up photograph'}</h2>
      {initial && <>
        <div className="field"><label htmlFor={id}>Assessment name</label>
          <input id={id} value={name} onChange={e=>setName(e.target.value)} required maxLength={120}
            placeholder="e.g., Left Forearm Spot" disabled={isSubmitting}/></div>
        <div className="field"><label htmlFor={id+'-desc'}>Location or description (optional)</label>
          <input id={id+'-desc'} value={description} onChange={e=>setDescription(e.target.value)}
            maxLength={1000} placeholder="Near my wrist" disabled={isSubmitting}/></div>
      </>}
      <div className="field"><label htmlFor={id+'-note'}>Photo note (optional)</label>
        <textarea id={id+'-note'} rows={3} value={notes} onChange={e=>setNotes(e.target.value)}
          maxLength={500} placeholder="Anything you’d like to remember" disabled={isSubmitting}/></div>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions">
        <button type="submit" className="btn primary" disabled={isSubmitting}>
          {isSubmitting ? 'Saving photograph…' : initial ? (file ? 'Save assessment' : 'Save without photo') : 'Save follow-up'}
        </button>
        {onCancel && <button type="button" className="text-link" onClick={onCancel} disabled={isSubmitting}>Cancel</button>}
      </div>
    </div>
  </form>;
}

export function CreateLesionForm(props) { return <AssessmentForm {...props} initial/>; }
export function AddRecordForm(props) { return <AssessmentForm {...props}/>; }
