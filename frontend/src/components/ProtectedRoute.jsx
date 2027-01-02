import { Link, Navigate, Outlet, useLocation } from 'react-router-dom';
import { ROUTES } from '../constants/routes.js';
import { useAuth } from '../context/AuthContext.jsx';

export function ProtectedRoute({ children }) {
  const { isAuthenticated, isLoading, sessionStatus, sessionError, checkAuth } = useAuth();
  const location = useLocation();

  if (isLoading) return <div role="status" className="empty">
    <h1>Verifying Session</h1><div className="skeleton w-1/2"/>
  </div>;
  if (!isAuthenticated && sessionStatus === 'error') return <div role="alert" className="empty">
    <h1>Unable to Verify Authentication Status</h1>
    <p>{sessionError || 'We could not reach the sign-in service.'}</p>
    <div className="actions"><button className="btn primary" onClick={() => checkAuth()}>Retry Session Check</button>
      <Link className="btn" to={ROUTES.LOGIN} state={{ from: location }}>Go to Sign In</Link></div>
  </div>;

  if (!isAuthenticated) {
    return <Navigate to={ROUTES.LOGIN} replace state={{ from: location }} />;
  }

  return children ?? <Outlet />;
}
