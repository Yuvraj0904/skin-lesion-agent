import { HTTP_STATUS } from '../constants/httpStatus.js';
import { createLesionService } from '../services/lesion.service.js';
import { ApiResponse } from '../utils/ApiResponse.js';
import { asyncHandler } from '../utils/asyncHandler.js';

function sendAuthorizedImage(res, { buffer, mimeType }) {
  res.setHeader('Content-Type', mimeType);
  res.setHeader('Cache-Control', 'private, no-store');
  res.setHeader('X-Content-Type-Options', 'nosniff');
  // Allow authenticated cookie-bearing cross-origin <img> tags from allowlisted frontend origin
  res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
  res.status(HTTP_STATUS.OK).send(buffer);
}

export function createLesionController(env, lesionDeps = {}) {
  const lesionService = lesionDeps.lesionService ?? createLesionService(env, lesionDeps);

  return {
    modelStatus: asyncHandler(async (req, res) => {
      const data = await lesionService.modelStatus({ userId: req.user.id });
      res.set('Cache-Control', 'private, no-store').json(new ApiResponse({ data }));
    }),
    predictRecord: asyncHandler(async (req, res) => {
      if (req.body != null && (typeof req.body !== 'object' || Array.isArray(req.body) ||
          Object.keys(req.body).length)) {
        return res.status(422).json({ success: false, message: 'Prediction accepts no client data.' });
      }
      const data = await lesionService.predictRecord({ userId: req.user.id,
        lesionId: req.params.lesionId, recordId: req.params.recordId });
      res.set('Cache-Control', 'private, no-store').json(new ApiResponse({ data }));
    }),
    create: asyncHandler(async (req, res) => {
      const { name, description, notes } = req.body;
      const result = await lesionService.createLesion({
        userId: req.user.id,
        name,
        description,
        notes,
        imageFile: req.uploadedImage ?? null,
      });

      res.status(HTTP_STATUS.CREATED).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.CREATED,
          message: 'Lesion record created successfully.',
          data: result,
        }),
      );
    }),

    list: asyncHandler(async (req, res) => {
      const lesions = await lesionService.listLesions({ userId: req.user.id });
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Lesion records retrieved successfully.',
          data: { lesions },
        }),
      );
    }),

    getDetails: asyncHandler(async (req, res) => {
      const details = await lesionService.getLesionDetails({
        userId: req.user.id,
        lesionId: req.params.lesionId,
      });
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Lesion details retrieved successfully.',
          data: details,
        }),
      );
    }),

    getRecords: asyncHandler(async (req, res) => {
      const records = await lesionService.getLesionRecords({
        userId: req.user.id,
        lesionId: req.params.lesionId,
      });
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Lesion history records retrieved successfully.',
          data: { records },
        }),
      );
    }),

    addRecord: asyncHandler(async (req, res) => {
      const result = await lesionService.addImageRecord({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        notes: req.body?.notes || '',
        imageFile: req.uploadedImage ?? null,
      });
      res.status(HTTP_STATUS.CREATED).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.CREATED,
          message: 'Historical image record added successfully.',
          data: result,
        }),
      );
    }),

    getRecordImage: asyncHandler(async (req, res) => {
      const image = await lesionService.getRecordImage({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        recordId: req.params.recordId,
      });
      sendAuthorizedImage(res, image);
    }),

    createComparison: asyncHandler(async (req, res) => {
      const { previousRecordId, currentRecordId, confirmSameLesion } = req.body;
      const comparison = await lesionService.requestComparison({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        previousRecordId: previousRecordId.trim(),
        currentRecordId: currentRecordId.trim(),
        confirmSameLesion,
      });
      res.status(HTTP_STATUS.CREATED).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.CREATED,
          message: 'Photographic lesion comparison completed.',
          data: { comparison },
        }),
      );
    }),

    getComparison: asyncHandler(async (req, res) => {
      const comparison = await lesionService.getComparison({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        comparisonId: req.params.comparisonId,
      });
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Comparison result retrieved successfully.',
          data: { comparison },
        }),
      );
    }),

    getComparisonArtifact: asyncHandler(async (req, res) => {
      const artifact = await lesionService.getComparisonArtifact({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        comparisonId: req.params.comparisonId,
        artifactName: req.params.artifactName,
      });
      sendAuthorizedImage(res, artifact);
    }),

    analyzeRecord: asyncHandler(async (req, res) => {
      const { previousRecordId, confirmSameLesion } = req.body;
      const analysis = await lesionService.analyzeLesionRecord({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        currentRecordId: req.params.currentRecordId,
        previousRecordId: previousRecordId.trim(),
        confirmSameLesion,
      });
      res.status(HTTP_STATUS.OK).json(
        new ApiResponse({
          statusCode: HTTP_STATUS.OK,
          message: 'Agentic longitudinal lesion analysis completed.',
          data: { analysis },
        }),
      );
    }),

    downloadReportPdf: asyncHandler(async (req, res) => {
      const body = req.body && typeof req.body === 'object' ? req.body : {};
      const { buffer, filename } = await lesionService.generateReportPdf({
        userId: req.user.id,
        lesionId: req.params.lesionId,
        currentRecordId: req.params.currentRecordId,
        previousRecordId:
          typeof body.previousRecordId === 'string' ? body.previousRecordId.trim() : null,
        comparisonId: typeof body.comparisonId === 'string' ? body.comparisonId.trim() : null,
        educationalExplanation: body.educationalExplanation ?? '',
        recommendedNextStep: body.recommendedNextStep ?? null,
        completionStatus: body.completionStatus ?? null,
        analysisTimestamp: body.analysisTimestamp ?? null,
        warnings: body.warnings ?? [],
        limitations: body.limitations ?? [],
        missingInformation: body.missingInformation ?? [],
      });
      res.setHeader('Content-Type', 'application/pdf');
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.setHeader('Cache-Control', 'private, no-store');
      res.setHeader('X-Content-Type-Options', 'nosniff');
      res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
      res.status(HTTP_STATUS.OK).send(buffer);
    }),
  };
}
