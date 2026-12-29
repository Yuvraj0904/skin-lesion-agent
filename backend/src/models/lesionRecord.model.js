import mongoose from 'mongoose';
import { classes } from '../services/prediction.js';

const probabilities = new mongoose.Schema(Object.fromEntries(classes.map(k =>
  [k, { type: Number, min: 0, max: 1, required: true }])), { _id: false, strict: 'throw' });
const digest = { type: String, required: true, match: /^[a-f0-9]{64}$/ };
const prediction = new mongoose.Schema({
  version: { type: String, required: true, match: /^[a-zA-Z0-9._-]{1,64}$/ },
  artifact_sha256: digest,
  image_sha256: digest,
  raw: { type: probabilities, required: true },
  calibrated: { type: probabilities, default: null },
  heatmap: { type: String, maxlength: 300000, default: null },
  explanation: { type: String, maxlength: 400, default: null },
  predictedAt: { type: Date, required: true },
}, { _id: false, strict: 'throw' });
import { LESION_CONSTRAINTS, imageReferenceSchema } from './lesion.model.js';

const NOTES_CONTROL_CHARS_REGEX = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/;

/**
 * Immutable historical image record belonging to a single user-owned lesion.
 * Uploading a new image creates a new document and never overwrites prior records.
 */
export const lesionRecordSchema = new mongoose.Schema(
  {
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      required: [true, 'Owner userId is required.'],
      index: true,
    },
    lesionId: {
      type: String,
      required: [true, 'Stable lesionId is required.'],
      trim: true,
      match: [/^[a-zA-Z0-9_-]{1,128}$/, 'lesionId must contain only safe identifier characters.'],
    },
    lesionRef: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Lesion',
      required: [true, 'lesionRef is required.'],
    },
    recordId: {
      type: String,
      required: [true, 'Stable recordId is required.'],
      trim: true,
      match: [/^[a-zA-Z0-9_-]{1,128}$/, 'recordId must contain only safe identifier characters.'],
    },
    imageReference: {
      type: imageReferenceSchema,
      required: [true, 'imageReference is required.'],
    },
    uploadTimestamp: {
      type: Date,
      required: [true, 'uploadTimestamp is required.'],
      default: Date.now,
    },
    notes: {
      type: String,
      default: '',
      trim: true,
      maxlength: [
        LESION_CONSTRAINTS.NOTES_MAX_LENGTH,
        `Notes must not exceed ${LESION_CONSTRAINTS.NOTES_MAX_LENGTH} characters.`,
      ],
      validate: {
        validator(value) {
          return typeof value === 'string' && !NOTES_CONTROL_CHARS_REGEX.test(value);
        },
        message: 'Notes must not contain invalid control characters.',
      },
    },
    mlPredictions: { type: [prediction], default: undefined },
    analysisResults: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    imageQuality: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    isOriginal: {
      type: Boolean,
      default: false,
    },
    imageValidationStatus: {
      type: String,
      enum: ['validated', 'unvalidated_service_unavailable'],
      default: 'validated',
    },
  },
  {
    timestamps: true,
    collection: 'lesion_records',
  },
);

lesionRecordSchema.index(
  { userId: 1, lesionId: 1, recordId: 1 },
  { unique: true, name: 'idx_lesion_records_user_lesion_record_unique' },
);
lesionRecordSchema.index(
  { userId: 1, lesionId: 1, uploadTimestamp: 1 },
  { name: 'idx_lesion_records_user_lesion_timeline' },
);

export const LesionRecord =
  mongoose.models.LesionRecord || mongoose.model('LesionRecord', lesionRecordSchema);
export default LesionRecord;
