import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Layout } from '../components/Layout.jsx';
import { ProtectedRoute } from '../components/ProtectedRoute.jsx';
import { ROUTES } from '../constants/routes.js';
import { DashboardPage } from '../pages/DashboardPage.jsx';
import { HomePage } from '../pages/HomePage.jsx';
import { LesionDetailPage } from '../pages/LesionDetailPage.jsx';
import { LesionsPage } from '../pages/LesionsPage.jsx';
import { LoginPage } from '../pages/LoginPage.jsx';
import { NotFoundPage } from '../pages/NotFoundPage.jsx';
import { RegisterPage } from '../pages/RegisterPage.jsx';
import { SystemStatusPage } from '../pages/SystemStatusPage.jsx';

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path={ROUTES.HOME} element={<HomePage />} />
        <Route path={ROUTES.STATUS} element={<SystemStatusPage />} />
        <Route path={ROUTES.LOGIN} element={<LoginPage />} />
        <Route path={ROUTES.REGISTER} element={<RegisterPage />} />

        <Route element={<ProtectedRoute />}>
          <Route path={ROUTES.DASHBOARD} element={<DashboardPage />} />
          <Route path={ROUTES.LESIONS} element={<LesionsPage />} />
          <Route path={ROUTES.LESION_DETAIL} element={<LesionDetailPage />} />
        </Route>

        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}

export function AppRouter() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
