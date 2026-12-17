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

  return (
    <div>
      <label htmlFor={id} className="block text-sm font-medium text-slate-200">
        {label}
      </label>
      <input
        id={id}
        name={name}
        type={type}
        value={value}
        onChange={onChange}
        autoComplete={autoComplete}
        placeholder={placeholder}
        disabled={disabled}
        aria-invalid={Boolean(error)}
        aria-describedby={describedBy}
        className={`mt-1.5 w-full rounded-xl border bg-slate-950/80 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 transition focus:outline-none focus:ring-2 ${
          error
            ? 'border-rose-500/70 focus:border-rose-400 focus:ring-rose-500/30'
            : 'border-slate-700 focus:border-cyan-400 focus:ring-cyan-500/30'
        } disabled:opacity-60`}
      />
      {hint ? (
        <p id={hintId} className="mt-1 text-xs text-slate-400">
          {hint}
        </p>
      ) : null}
      {error ? (
        <p id={errorId} role="alert" className="mt-1.5 text-xs text-rose-300">
          {error}
        </p>
      ) : null}
    </div>
  );
}
