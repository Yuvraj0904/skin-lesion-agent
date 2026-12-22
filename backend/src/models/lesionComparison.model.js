import mongoose from 'mongoose';

/**
 * Persistent record of a verified, user-confirmed longitudinal image comparison.
 * Stores opaque storage keys for generated visualization artifacts (never raw image bytes).
 */
export const lesionComparisonSchema = new mongoose.Schema(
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
    comparisonId: {
      type: String,
      required: [true, 'comparisonId is required.'],
      trim: true,
      match: [/^[a-zA-Z0-9_-]{1,128}$/, 'comparisonId must contain only safe identifier characters.'],
    },
    previousRecordId: {
      type: String,
      required: [true, 'previousRecordId is required.'],
      trim: true,
    },
    currentRecordId: {
      type: String,
      required: [true, 'currentRecordId is required.'],
      trim: true,
    },
    comparisonTimestamp: {
      type: Date,
      required: true,
      default: Date.now,
    },
    userConfirmedSameLesion: {
      type: Boolean,
      required: true,
      validate: {
        validator(value) {
          return value === true;
        },
        message: 'Explicit user confirmation that both records show the same lesion is required.',
      },
    },
    confirmedAt: {
      type: Date,
      required: true,
    },
    reliability: {
      type: String,
      enum: ['reliable', 'limited', 'unreliable'],
      required: true,
    },
    reliabilityReasons: {
      type: [String],
      default: [],
    },
    previousImageQuality: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    currentImageQuality: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    alignment: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    detectedDifferences: {
      type: mongoose.Schema.Types.Mixed,
      default: null,
    },
    unavailableMeasurements: {
      type: [String],
      default: [],
    },
    warnings: {
      type: [String],
      default: [],
    },
    limitations: {
      type: [String],
      default: [],
    },
    disclaimer: {
      type: String,
      required: true,
    },
    artifactKeys: {
      previous: { type: String, default: null },
      current: { type: String, default: null },
      aligned: { type: String, default: null },
      overlay: { type: String, default: null },
      difference: { type: String, default: null },
      composite: { type: String, default: null },
    },
  },
  {
    timestamps: true,
    collection: 'lesion_comparisons',
  },
);

lesionComparisonSchema.index(
  { userId: 1, lesionId: 1, comparisonId: 1 },
  { unique: true, name: 'idx_lesion_comparisons_user_lesion_cmp_unique' },
);
lesionComparisonSchema.index(
  { userId: 1, lesionId: 1, comparisonTimestamp: -1 },
  { name: 'idx_lesion_comparisons_user_lesion_time' },
);

export const LesionComparison =
  mongoose.models.LesionComparison ||
  mongoose.model('LesionComparison', lesionComparisonSchema);
export default LesionComparison;
