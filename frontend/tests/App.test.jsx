import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import { loadFrontendEnv } from '../src/config/env.js';
import { AppProvider } from '../src/context/AppContext.jsx';
import { AppRoutes } from '../src/routes/AppRouter.jsx';

const unauthenticatedAuthApi = {
  getCurrentUser: async () => {
    const err = new Error('Authentication required.');
    err.statusCode = 401;
    err.code = 'UNAUTHORIZED';
    throw err;
  },
  login: async () => {
    throw new Error('Not implemented in foundation test');
  },
  register: async () => {
    throw new Error('Not implemented in foundation test');
  },
  logout: async () => ({ success: true, data: null }),
};

describe('Frontend Environment & Foundation Routing', () => {
  it('validates VITE_API_BASE_URL configuration', () => {
    const valid = loadFrontendEnv({ VITE_API_BASE_URL: 'http://localhost:5000/api/', MODE: 'test' });
    expect(valid.apiBaseUrl).toBe('http://localhost:5000/api');

    expect(() => loadFrontendEnv({})).toThrow(/VITE_API_BASE_URL/);
    expect(() => loadFrontendEnv({ VITE_API_BASE_URL: 'ftp://invalid.example.com' })).toThrow(
      /http:\/\/ or https:\/\//,
    );
  });

  it('renders the public overview page without authentication', async () => {
    render(
      <AppProvider authApi={unauthenticatedAuthApi}>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </AppProvider>,
    );

    expect(
      screen.getByRole('heading', { level: 1, name: /Agentic AI-Based Skin Lesion Analysis/i }),
    ).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Inspect System Health/i })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByRole('link', { name: /Sign In/i }).length).toBeGreaterThan(0);
    });
  });

  it('renders 404 page for unknown routes', async () => {
    render(
      <AppProvider authApi={unauthenticatedAuthApi}>
        <MemoryRouter initialEntries={['/does-not-exist']}>
          <AppRoutes />
        </MemoryRouter>
      </AppProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText(/Page Not Found/i)).toBeInTheDocument();
    });
  });
});
