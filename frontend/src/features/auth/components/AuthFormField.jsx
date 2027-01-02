import { useState } from 'react';
import { Eye, EyeOff } from 'lucide-react';

export function AuthFormField({
  id,
  name,
  type = 'text',
  label,
  value,
  onChange,
  autoComplete,
  placeholder,
  error,
  disabled = false,
  hint,
}) {
  const errorId = `${id}-error`;
  const hintId = `${id}-hint`;
  const describedBy = [error ? errorId : null, hint ? hintId : null].filter(Boolean).join(' ') || undefined;

  const [visible, show] = useState(false);
  const password = type === 'password';
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    <div className={password ? 'password' : undefined}>
      <input id={id} name={name} type={visible ? 'text' : type} value={value} onChange={onChange}
        autoComplete={autoComplete} placeholder={placeholder} disabled={disabled}
        aria-invalid={Boolean(error)} aria-describedby={describedBy} />
      {password && <button type="button" aria-label={visible ? 'Hide password' : 'Show password'}
        aria-pressed={visible} onClick={() => show(!visible)} disabled={disabled}>
        {visible ? <EyeOff size={20}/> : <Eye size={20}/>}
      </button>}
    </div>
    {hint && <small id={hintId}>{hint}</small>}
    {error && <p id={errorId} role="alert" className="caption" style={{color:'var(--error)'}}>{error}</p>}
  </div>;
}
