import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { defaultAuthApi } from '../features/auth/api/authApi.js';

const AuthContext = createContext(null);

function isUnauthenticatedStatus(error) {
  return error?.statusCode === 401 || error?.statusCode === 403;
}

export function AuthProvider({ children, authApi = defaultAuthApi }) {
  const [user, setUser] = useState(null);
  const [isLoading, setIsLoading] = useState(true);
  const [sessionStatus, setSessionStatus] = useState('loading');
  const [sessionError, setSessionError] = useState(null);
  const [logoutNotice, setLogoutNotice] = useState(null);
  const [sessionExpiredNotice, setSessionExpiredNotice] = useState(null);
  const [isLoggingOut, setIsLoggingOut] = useState(false);

  const mountedRef = useRef(true);
  const hasInitializedRef = useRef(false);
  const inFlightCheckRef = useRef(null);
  const inFlightLogoutRef = useRef(null);
  const authEpochRef = useRef(0);
  const sessionExpiredHandledRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const checkAuth = useCallback(async () => {
    if (inFlightCheckRef.current) {
      return inFlightCheckRef.current;
    }

      const requestEpoch = authEpochRef.current;
      if (mountedRef.current) {
        setIsLoading(true);
        setSessionError(null);
      }

      const promise = (async () => {
        try {
          const currentUser = await authApi.getCurrentUser();
          if (!mountedRef.current || requestEpoch !== authEpochRef.current) {
            return null;
          }
          sessionExpiredHandledRef.current = false;
          setUser(currentUser);
          setSessionStatus('authenticated');
          setSessionError(null);
          setSessionExpiredNotice(null);
          return currentUser;
        } catch (error) {
          if (!mountedRef.current || requestEpoch !== authEpochRef.current) {
            return null;
          }

          if (isUnauthenticatedStatus(error)) {
            setUser(null);
            setSessionStatus('unauthenticated');
            setSessionError(null);
            return null;
          }

          // Preserve non-401 network/server failures separately instead of treating outages as confirmed logout.
          setSessionStatus('error');
          setSessionError(
            error?.message || 'Unable to verify your authentication session right now.',
          );
          return null;
        } finally {
          if (inFlightCheckRef.current === promise) {
            inFlightCheckRef.current = null;
          }
          if (mountedRef.current && requestEpoch === authEpochRef.current) {
            setIsLoading(false);
          }
        }
      })();

      inFlightCheckRef.current = promise;
      return promise;
  }, [authApi]);

  useEffect(() => {
    if (hasInitializedRef.current) {
      return;
    }
    hasInitializedRef.current = true;
    checkAuth();
  }, [checkAuth]);

  const register = useCallback(
    async ({ name, email, password }) => {
      return authApi.register({ name, email, password });
    },
    [authApi],
  );

  const login = useCallback(
    async ({ email, password }) => {
      authEpochRef.current += 1;
      const loginEpoch = authEpochRef.current;
      const authenticatedUser = await authApi.login({ email, password });

      if (mountedRef.current && loginEpoch === authEpochRef.current) {
        sessionExpiredHandledRef.current = false;
        setUser(authenticatedUser);
        setSessionStatus('authenticated');
        setSessionError(null);
        setLogoutNotice(null);
        setSessionExpiredNotice(null);
        setIsLoading(false);
      }

      return authenticatedUser;
    },
    [authApi],
  );

  const logout = useCallback(async () => {
    if (inFlightLogoutRef.current) {
      return inFlightLogoutRef.current;
    }

    authEpochRef.current += 1;
    const logoutEpoch = authEpochRef.current;
    if (mountedRef.current) {
      setIsLoggingOut(true);
    }

    const promise = (async () => {
      let logoutError = null;
      try {
        await authApi.logout();
      } catch (error) {
        logoutError = error;
      } finally {
        if (inFlightLogoutRef.current === promise) {
          inFlightLogoutRef.current = null;
        }
        if (mountedRef.current) {
          setIsLoggingOut(false);
          if (logoutEpoch === authEpochRef.current) {
            setUser(null);
            setSessionStatus('unauthenticated');
            setSessionError(null);
            setSessionExpiredNotice(null);
            setLogoutNotice(logoutError ? logoutError.message : null);
            setIsLoading(false);
          }
        }
      }

      return {
        ok: !logoutError,
        error: logoutError ? logoutError.message : null,
      };
    })();

    inFlightLogoutRef.current = promise;
    return promise;
  }, [authApi]);

  const clearLogoutNotice = useCallback(() => {
    setLogoutNotice(null);
  }, []);

  const clearSessionExpiredNotice = useCallback(() => {
    setSessionExpiredNotice(null);
  }, []);

  const handleSessionExpired = useCallback(
    (message = 'Your session has expired. Please sign in again.') => {
      if (sessionExpiredHandledRef.current) {
        return;
      }
      sessionExpiredHandledRef.current = true;
      authEpochRef.current += 1;
      if (mountedRef.current) {
        setUser(null);
        setSessionStatus('unauthenticated');
        setSessionError(null);
        setLogoutNotice(null);
        setSessionExpiredNotice(message);
        setIsLoading(false);
      }
    },
    [],
  );

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      isLoading,
      sessionStatus,
      sessionError,
      logoutNotice,
      sessionExpiredNotice,
      isLoggingOut,
      register,
      login,
      logout,
      checkAuth,
      clearLogoutNotice,
      clearSessionExpiredNotice,
      handleSessionExpired,
    }),
    [
      user,
      isLoading,
      sessionStatus,
      sessionError,
      logoutNotice,
      sessionExpiredNotice,
      isLoggingOut,
      register,
      login,
      logout,
      checkAuth,
      clearLogoutNotice,
      clearSessionExpiredNotice,
      handleSessionExpired,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used inside an AuthProvider.');
  }
  return context;
}
