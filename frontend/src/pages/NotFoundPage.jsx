import { Link } from 'react-router-dom';

export function NotFoundPage() {
  return <section className="empty">
    <p className="eyebrow">404</p><h1>Page not found</h1>
    <p>This page may have moved. Return to your journal to continue.</p>
    <Link className="btn primary" to="/">Return to overview</Link>
  </section>;
}
