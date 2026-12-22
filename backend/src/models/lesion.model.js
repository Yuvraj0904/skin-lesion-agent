import mongoose from 'mongoose';

export const LESION_CONSTRAINTS = Object.freeze({
  ID_MAX_LENGTH: 128,
  NAME_MIN_LENGTH: 1,
  NAME_MAX_LENGTH: 120,
  DESCRIPTION_MAX_LENGTH: 1000,
  NOTES_MAX_LENGTH: 500,
  FILENAME_MAX_LENGTH: 200,
});

const CONTROL_CHARS_REGEX = /[\x00-\x1f\x7f]/;
const DESCRIPTION_CONTROL_CHARS_REGEX = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/;

export const imageReferenceSchema = new mongoose.Schema(
  {
    storageKey: {
      type: String,
      required: [true, 'Image storage key is required.'],
      trim: true,
      maxlength: 300,
    },
    sha256: {
      type: String,
      required: [true, 'Image SHA-256 digest is required.'],
      match: [/^[a-f0-9]{64}$/, 'Image digest must be a valid SHA-256 hex string.'],
    },
    mimeType: {
      type: String,
      required: [true, 'Image MIME type is required.'],
      enum: ['image/jpeg', 'image/png', 'image/webp'],
    },
    fileSizeBytes: {
      type: Number,
      required: [true, 'Image file size is required.'],
      min: 1,
    },
    width: {
      type: Number,
      default: null,
    },
    height: {
      type: Number,
      default: null,
    },
    originalFilename: {
      type: String,
      default: 'upload',
      maxlength: LESION_CONSTRAINTS.FILENAME_MAX_LENGTH,
    },
  },
  { _id: false },
);

const comparisonHistoryEntrySchema = new mongoose.Schema(
  {
    comparisonId: {
      type: String,
      required: true,
      trim: true,
    },
    comparisonRef: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'LesionComparison',
      required: true,
    },
    previousRecordId: {
      type: String,
      required: true,
      trim: true,
    },
    currentRecordId: {
      type: String,
      required: true,
      trim: true,
    },
    reliability: {
      type: String,
      enum: ['reliable', 'limited', 'unreliable'],
      required: true,
    },
    comparisonTimestamp: {
      type: Date,
      required: true,
    },
  },
  { _id: false },
);

export const lesionSchema = new mongoose.Schema(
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
      match: [/^[a-zA-Z0-9_-]{1,128}$/, 'lesionId must contain only alphanumeric, underscore, or hyphen characters.'],
    },
    name: {
      type: String,
      required: [true, 'Lesion name is required.'],
      trim: true,
      minlength: [LESION_CONSTRAINTS.NAME_MIN_LENGTH, 'Lesion name is required.'],
      maxlength: [
        LESION_CONSTRAINTS.NAME_MAX_LENGTH,
        `Lesion name must not exceed ${LESION_CONSTRAINTS.NAME_MAX_LENGTH} characters.`,
      ],
      validate: {
        validator(value) {
          return typeof value === 'string' && !CONTROL_CHARS_REGEX.test(value);
        },
        message: 'Lesion name must not contain control characters.',
      },
    },
    description: {
      type: String,
      default: '',
      trim: true,
      maxlength: [
        LESION_CONSTRAINTS.DESCRIPTION_MAX_LENGTH,
        `Description must not exceed ${LESION_CONSTRAINTS.DESCRIPTION_MAX_LENGTH} characters.`,
      ],
      validate: {
        validator(value) {
          return typeof value === 'string' && !DESCRIPTION_CONTROL_CHARS_REGEX.test(value);
        },
        message: 'Description must not contain invalid control characters.',
      },
    },
    originalImageReference: {
      type: imageReferenceSchema,
      default: null,
    },
    uploadTimestamp: {
      type: Date,
      required: [true, 'uploadTimestamp is required.'],
      default: Date.now,
    },
    latestUploadTimestamp: {
      type: Date,
      required: true,
      default: Date.now,
    },
    recordCount: {
      type: Number,
      default: 0,
      min: 0,
    },
    analysisResults: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    imageQuality: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    comparisonHistory: {
      type: [comparisonHistoryEntrySchema],
      default: [],
    },
  },
  {
    timestamps: true,
    collection: 'lesions',
  },
);

lesionSchema.index(
  { userId: 1, lesionId: 1 },
  { unique: true, name: 'idx_lesions_user_lesion_unique' },
);
lesionSchema.index(
  { userId: 1, latestUploadTimestamp: -1 },
  { name: 'idx_lesions_user_latest_upload' },
);

export const Lesion = mongoose.models.Lesion || mongoose.model('Lesion', lesionSchema);
export default Lesion;
