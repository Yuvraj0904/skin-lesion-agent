import { loadFrontendEnv } from './config/env.js';
import { AppProvider } from './context/AppContext.jsx';
import { AppRouter } from './routes/AppRouter.jsx';

export function App() {
  try {
    loadFrontendEnv();
  } catch {
    return (
      <main className="wrap page">
        <div className="empty">
          <h1 >Service unavailable</h1>
          <p>Check your connection and try refreshing the page.</p>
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
