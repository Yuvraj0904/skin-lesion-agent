import { loadFrontendEnv } from './config/env.js';
import { AppProvider } from './context/AppContext.jsx';
import { AppRouter } from './routes/AppRouter.jsx';

export function App() {
  try {
    loadFrontendEnv();
  } catch (configError) {
    return (
      <main className="min-h-screen flex items-center justify-center bg-slate-950 p-6 text-slate-100">
        <div className="max-w-lg rounded-2xl border border-rose-500/40 bg-rose-950/30 p-6">
          <h1 className="text-lg font-semibold text-rose-200">Frontend Configuration Error</h1>
          <p className="mt-2 text-sm text-rose-300">{configError.message}</p>
        </div>
      </main>
    );
  }

  return (
    <AppProvider>
      <AppRouter />
    </AppProvider>
  );
}

export default App;
