import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { loadFrontendEnv } from '../src/config/env.js';
import { AppProvider } from '../src/context/AppContext.jsx';
import { AppRoutes } from '../src/routes/AppRouter.jsx';

describe('Frontend Environment & Foundation Routing', () => {
  it('validates VITE_API_BASE_URL configuration', () => {
    const valid = loadFrontendEnv({ VITE_API_BASE_URL: 'http://localhost:5000/api/', MODE: 'test' });
    expect(valid.apiBaseUrl).toBe('http://localhost:5000/api');

    expect(() => loadFrontendEnv({})).toThrow(/VITE_API_BASE_URL/);
    expect(() => loadFrontendEnv({ VITE_API_BASE_URL: 'ftp://invalid.example.com' })).toThrow(
      /http:\/\/ or https:\/\//,
    );
  });

  it('renders the foundation overview page', () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </AppProvider>,
    );

    expect(
      screen.getByRole('heading', { level: 1, name: /Agentic AI-Based Skin Lesion Analysis/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Inspect System Health/i })).toBeInTheDocument();
  });

  it('renders 404 page for unknown routes', () => {
    render(
      <AppProvider>
        <MemoryRouter initialEntries={['/does-not-exist']}>
          <AppRoutes />
        </MemoryRouter>
      </AppProvider>,
    );

    expect(screen.getByText(/Page Not Found/i)).toBeInTheDocument();
  });
});
