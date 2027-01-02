import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, ChevronDown, Menu, X } from 'lucide-react';
import { useAuth } from '../context/AuthContext.jsx';
import { ROUTES } from '../constants/routes.js';

export function Layout() {
  const { isAuthenticated, isLoading, isLoggingOut, logout, user } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const menu = useRef(null);
  const trigger = useRef(null);
  const account = useRef(null);
  useEffect(() => {
    setOpen(false);
    if (account.current) account.current.open = false;
    document.documentElement.scrollTop = 0;
  }, [location.pathname, location.search]);
  useEffect(() => {
    const dismiss = event => {
      if (account.current?.open && (event.key === 'Escape' ||
        (event.type === 'pointerdown' && !account.current.contains(event.target)))) {
        account.current.open = false;
        if (event.key === 'Escape') {
          account.current.querySelector('summary').focus();
          return;
        }
      }
      if (event.key === 'Escape' && open) { setOpen(false); trigger.current?.focus(); }
      if (event.type === 'pointerdown' && !menu.current?.contains(event.target)) setOpen(false);
    };
    document.addEventListener('keydown', dismiss);
    document.addEventListener('pointerdown', dismiss);
    return () => { document.removeEventListener('keydown', dismiss); document.removeEventListener('pointerdown', dismiss); };
  }, [open]);
  async function signOut() {
    await logout();
    navigate(ROUTES.LOGIN, { replace: true });
  }
  return <div className="shell">
    <a className="skip" href="#content">Skip to content</a>
    <header className="masthead">
      <div className="wrap mast-row" ref={menu}>
        <Link className="brand" to={isAuthenticated ? ROUTES.DASHBOARD : ROUTES.HOME}>
          <img src="/dg.svg" alt="" width="38" height="38" />DermaGuard <span>AI</span>
        </Link>
        <button className="menu-toggle" type="button" aria-label="Navigation" aria-expanded={open}
          aria-controls="primary-nav" ref={trigger} onClick={() => setOpen(!open)}>
          {open ? <X /> : <Menu />}
        </button>
        <nav id="primary-nav" aria-label="Main navigation" className={open ? 'nav open' : 'nav'}>
          {isAuthenticated ? <>
            <NavLink to={ROUTES.DASHBOARD}>Home</NavLink>
            <NavLink to={ROUTES.LESIONS} className={location.search ? "new-entry" : undefined}>Assessment history</NavLink>
            <Link className="btn primary" to="/lesions?new=1" onClick={() => setOpen(false)}>New assessment <ArrowRight /></Link>
            <details className="account" ref={account}>
              <summary aria-label="Account"><span>{user?.name?.slice(0,1).toUpperCase()}</span><ChevronDown /></summary>
              <div><strong>{user?.name}</strong><p>{user?.email}</p>
                <button disabled={isLoggingOut} onClick={signOut}>{isLoggingOut ? 'Signing out…' : 'Sign Out'}</button>
              </div>
            </details>
          </> : !isLoading ? <>
            <NavLink to={ROUTES.HOME} end>Overview</NavLink>
            <NavLink to={ROUTES.LOGIN}>Sign In</NavLink>
            <Link to={ROUTES.REGISTER} className="btn primary">Create account <ArrowRight /></Link>
          </> : <span>Checking your session…</span>}
        </nav>
      </div>
    </header>
    <main className="wrap page" id="content" key={location.pathname}><Outlet /></main>
    <footer className="foot"><div className="wrap spread">
      <span>AI-assisted assessment. Not a confirmed medical diagnosis.</span>
      <Link to={ROUTES.STATUS}>System status</Link>
    </div></footer>
  </div>;
}
