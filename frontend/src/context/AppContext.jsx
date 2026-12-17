import { createContext, useContext, useMemo } from 'react';
import { AuthProvider } from './AuthContext.jsx';

const AppContext = createContext(null);

export function AppProvider({ children, authApi }) {
  const value = useMemo(
    () => ({
      appName: 'DermaGuard AI',
      phase: 'Phase 2 — Authentication & Access Control',
    }),
    [],
  );

  return (
    <AppContext.Provider value={value}>
      <AuthProvider authApi={authApi}>{children}</AuthProvider>
    </AppContext.Provider>
  );
}

export function useAppContext() {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useAppContext must be used inside an AppProvider.');
  }
  return context;
}
