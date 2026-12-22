import { useId, useState } from 'react';
import { validateImageFileClient } from '../api/lesionsApi.js';

export function CreateLesionForm({ onSubmit, isSubmitting, onCancel }) {
  const nameId = useId();
  const descId = useId();
  const notesId = useId();
  const fileId = useId();

  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [notes, setNotes] = useState('');
  const [imageFile, setImageFile] = useState(null);
  const [localError, setLocalError] = useState('');

  async function handleSubmit(event) {
    event.preventDefault();
    setLocalError('');

    const trimmedName = name.trim();
    if (!trimmedName) {
      setLocalError('Please enter a name or label for this lesion.');
      return;
    }
    if (trimmedName.length > 120) {
      setLocalError('Lesion name must not exceed 120 characters.');
      return;
    }
    if (imageFile) {
      const fileError = validateImageFileClient(imageFile);
      if (fileError) {
        setLocalError(fileError);
        return;
      }
    }

    try {
      await onSubmit({
        name: trimmedName,
        description: description.trim(),
        notes: notes.trim(),
        imageFile,
      });
      setName('');
      setDescription('');
      setNotes('');
      setImageFile(null);
    } catch (error) {
      setLocalError(error?.message || 'Unable to create lesion record.');
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      noValidate
      className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6"
    >
      <div className="flex items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-semibold text-white">Create Lesion Record</h2>
          <p className="mt-1 text-xs text-slate-400">
            Track an individual skin spot over time under one stable identifier.
          </p>
        </div>
        {onCancel ? (
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg px-2 py-1 text-xs text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            Cancel
          </button>
        ) : null}
      </div>

      {localError ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200"
        >
          {localError}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <label htmlFor={nameId} className="block text-sm font-medium text-slate-200">
            Lesion Name / Label <span className="text-rose-400">*</span>
          </label>
          <input
            id={nameId}
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            maxLength={120}
            placeholder="e.g., Left Forearm Spot"
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        <div className="sm:col-span-2">
          <label htmlFor={descId} className="block text-sm font-medium text-slate-200">
            Description (optional)
          </label>
          <textarea
            id={descId}
            rows={2}
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            maxLength={1000}
            placeholder="Location note or reminder to help identify the same spot later"
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        <div>
          <label htmlFor={fileId} className="block text-sm font-medium text-slate-200">
            Initial Photograph (JPEG, PNG, or WebP)
          </label>
          <input
            id={fileId}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              const selected = e.target.files?.[0] || null;
              setImageFile(selected);
              setLocalError('');
            }}
            className="mt-1.5 block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-cyan-200 hover:file:bg-cyan-500/30"
          />
        </div>

        <div>
          <label htmlFor={notesId} className="block text-sm font-medium text-slate-200">
            Photo Note (optional)
          </label>
          <input
            id={notesId}
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            maxLength={500}
            placeholder="e.g., Indoor daylight, baseline photo"
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-end gap-3 pt-2">
        <button
          type="submit"
          disabled={isSubmitting}
          className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isSubmitting ? 'Creating...' : 'Create Lesion'}
        </button>
      </div>
    </form>
  );
}

export function AddRecordForm({ onSubmit, isSubmitting }) {
  const fileId = useId();
  const notesId = useId();

  const [imageFile, setImageFile] = useState(null);
  const [notes, setNotes] = useState('');
  const [localError, setLocalError] = useState('');

  async function handleSubmit(event) {
    event.preventDefault();
    setLocalError('');

    const fileError = validateImageFileClient(imageFile);
    if (fileError) {
      setLocalError(fileError);
      return;
    }

    try {
      const succeeded = await onSubmit({ imageFile, notes: notes.trim() });
      // Reset inputs only after a genuine completed upload, never on abort/stale cancellation.
      if (succeeded === true) {
        setImageFile(null);
        setNotes('');
        event.target.reset?.();
      }
    } catch (error) {
      setLocalError(error?.message || 'Unable to upload new image record.');
    }
  }

  return (
    <form
      onSubmit={handleSubmit}
      noValidate
      className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6"
    >
      <div>
        <h2 className="text-base font-semibold text-white">Add Follow-Up Photograph</h2>
        <p className="mt-1 text-xs text-slate-400">
          Appends a new immutable timestamped record to this lesion without overwriting previous photos.
        </p>
      </div>

      {localError ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200"
        >
          {localError}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label htmlFor={fileId} className="block text-sm font-medium text-slate-200">
            Photograph <span className="text-rose-400">*</span>
          </label>
          <input
            id={fileId}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              setImageFile(e.target.files?.[0] || null);
              setLocalError('');
            }}
            className="mt-1.5 block w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-cyan-500/20 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-cyan-200 hover:file:bg-cyan-500/30"
          />
        </div>
        <div>
          <label htmlFor={notesId} className="block text-sm font-medium text-slate-200">
            Note (optional)
          </label>
          <input
            id={notesId}
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            maxLength={500}
            placeholder="Lighting or camera angle note"
            className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>
      </div>

      <div className="flex justify-end">
        <button
          type="submit"
          disabled={isSubmitting}
          className="rounded-xl bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isSubmitting ? 'Uploading...' : 'Upload Image Record'}
        </button>
      </div>
    </form>
  );
}
