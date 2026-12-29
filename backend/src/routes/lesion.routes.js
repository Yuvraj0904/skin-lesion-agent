import { Router } from 'express';
import { createLesionController } from '../controllers/lesion.controller.js';
import { createAuthenticate } from '../middleware/authenticate.js';
import { createAnalysisRateLimiter } from '../middleware/rateLimiter.js';
import { createSingleImageUploadMiddleware } from '../middleware/uploadImage.js';
import { validateRequest } from '../middleware/validateRequest.js';
import { rejectUnexpectedQueryParams } from '../validators/common.validator.js';
import {
  validateAddRecordBody,
  validateAnalyzeRequestBody,
  validateComparisonArtifactParams,
  validateComparisonRequestBody,
  validateCreateLesionBody,
  validateLesionAndComparisonParams,
  validateLesionAndCurrentRecordParams,
  validateLesionAndRecordParams,
  validateLesionIdParam,
  validateReportPdfRequestBody,
} from '../validators/lesion.validator.js';

export function createLesionRoutes(env, deps = {}) {
  const router = Router();
  const safeDeps = deps && typeof deps === 'object' ? deps : {};
  const authDeps = safeDeps.authDeps && typeof safeDeps.authDeps === 'object' ? safeDeps.authDeps : {};
  const authenticate =
    safeDeps.authenticate ?? authDeps.authenticate ?? createAuthenticate(env, authDeps);
  const analysisRateLimiter = safeDeps.analysisRateLimiter ?? createAnalysisRateLimiter(env);
  const controller = createLesionController(env, safeDeps);

  const optionalImageUpload = createSingleImageUploadMiddleware({
    fieldName: 'image',
    maxFileBytes: env.maxUploadBytes ?? 10 * 1024 * 1024,
    required: false,
  });
  const requiredImageUpload = createSingleImageUploadMiddleware({
    fieldName: 'image',
    maxFileBytes: env.maxUploadBytes ?? 10 * 1024 * 1024,
    required: true,
  });

  // Every lesion endpoint strictly requires an authenticated session.
  router.use(authenticate);

  router.get('/ml/status', validateRequest({ query: rejectUnexpectedQueryParams([]) }),
    controller.modelStatus);
  router.post('/:lesionId/records/:recordId/predict', analysisRateLimiter,
    validateRequest({ query: rejectUnexpectedQueryParams([]), params: validateLesionAndRecordParams }),
    controller.predictRecord);

  router.post(
    '/',
    optionalImageUpload,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      body: validateCreateLesionBody,
    }),
    controller.create,
  );

  router.get(
    '/',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
    }),
    controller.list,
  );

  router.get(
    '/:lesionId',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionIdParam,
    }),
    controller.getDetails,
  );

  router.get(
    '/:lesionId/records',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionIdParam,
    }),
    controller.getRecords,
  );

  router.post(
    '/:lesionId/records',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionIdParam,
    }),
    requiredImageUpload,
    validateRequest({
      body: validateAddRecordBody,
    }),
    controller.addRecord,
  );

  router.get(
    '/:lesionId/records/:recordId/image',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionAndRecordParams,
    }),
    controller.getRecordImage,
  );

  router.post(
    '/:lesionId/records/:currentRecordId/analyze',
    analysisRateLimiter,
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionAndCurrentRecordParams,
      body: validateAnalyzeRequestBody,
    }),
    controller.analyzeRecord,
  );

  router.post(
    '/:lesionId/records/:currentRecordId/report/pdf',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionAndCurrentRecordParams,
      body: validateReportPdfRequestBody,
    }),
    controller.downloadReportPdf,
  );

  router.post(
    '/:lesionId/comparisons',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionIdParam,
      body: validateComparisonRequestBody,
    }),
    controller.createComparison,
  );

  router.get(
    '/:lesionId/comparisons/:comparisonId',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateLesionAndComparisonParams,
    }),
    controller.getComparison,
  );

  router.get(
    '/:lesionId/comparisons/:comparisonId/artifacts/:artifactName',
    validateRequest({
      query: rejectUnexpectedQueryParams([]),
      params: validateComparisonArtifactParams,
    }),
    controller.getComparisonArtifact,
  );

  return router;
}
