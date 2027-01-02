import crypto from 'node:crypto';
import { modelStatus, predictRecord, savedPredictions, pdfPrediction } from './prediction.js';
import { HTTP_STATUS } from '../constants/httpStatus.js';
import { Lesion } from '../models/lesion.model.js';
import { LesionComparison } from '../models/lesionComparison.model.js';
import { LesionRecord } from '../models/lesionRecord.model.js';
import { ApiError } from '../utils/ApiError.js';
import { createAgentClient } from './agentClient.service.js';
import {
  createImageStorageService,
  validateUploadedImageFile,
  verifyBufferDigest,
} from './imageStorage.service.js';

const ARTIFACT_FIELD_MAP = Object.freeze({
  previous: 'previous_png_b64',
  current: 'current_png_b64',
  aligned: 'aligned_png_b64',
  overlay: 'overlay_png_b64',
  difference: 'difference_png_b64',
  composite: 'composite_png_b64',
});

const VALID_RELIABILITY_VALUES = new Set(['reliable', 'limited', 'unreliable']);
const VALID_ALIGNMENT_STATUSES = new Set(['succeeded', 'unreliable', 'failed', 'skipped']);
const VALID_COMPLETION_STATUSES = new Set([
  'completed',
  'completed_with_warnings',
  'quality_insufficient',
  'incomplete_max_iterations',
  'failed',
]);
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const MAX_ARTIFACT_BYTES = 15 * 1024 * 1024;
const MAX_AGENT_HISTORY_RECORDS = 50;
const MAX_AGENT_HISTORY_BYTES = 65536;
const MAX_AGENT_SUMMARY_LENGTH = 8000;
const MAX_AGENT_LIST_ITEMS = 100;
const MAX_AGENT_LIST_ITEM_LENGTH = 1000;
const MAX_AGENT_DISCLAIMER_LENGTH = 2000;
const MAX_AGENT_SHORT_STR_LENGTH = 128;

const ALLOWED_AGENT_TOP_LEVEL_KEYS = new Set([
  'request_id',
  'completion_status',
  'agent_summary',
  'prompt_version',
  'tools_selected',
  'tools_executed',
  'tool_execution_history',
  'image_quality',
  'image_preprocessing',
  'visual_features',
  'historical_records',
  'lesion_comparison',
  'safety_validation',
  'final_report',
  'missing_information',
  'warnings',
  'iterations',
  'disclaimer',
]);
const ALLOWED_TOOL_EXEC_KEYS = new Set([
  'tool_name',
  'status',
  'duration_ms',
  'error_code',
  'message',
]);
const VALID_TOOL_EXEC_STATUSES = new Set(['succeeded', 'unavailable', 'blocked', 'failed']);
const ALLOWED_HISTORY_RESULT_KEYS = new Set([
  'status',
  'records',
  'message',
  'source',
  'lesion_id',
  'rejected_count',
]);
const VALID_HISTORY_STATUSES = new Set([
  'available',
  'empty',
  'unauthenticated',
  'unavailable',
  'error',
]);
const ALLOWED_HISTORY_ITEM_KEYS = new Set([
  'record_id',
  'recorded_at',
  'summary',
  'image_sha256',
  'quality_status',
  'lesion_id',
  'image_available',
]);
const ALLOWED_COMPARISON_RESULT_KEYS = new Set([
  'status',
  'method',
  'reference_source',
  'matches',
  'limitations',
  'message',
  'reliability',
  'comparison_id',
  'lesion_id',
  'previous_record_id',
  'current_record_id',
  'longitudinal_details',
]);
const VALID_COMPARISON_STATUSES = new Set(['available', 'unavailable', 'blocked', 'error']);
const ALLOWED_REF_MATCH_KEYS = new Set([
  'reference_id',
  'similarity_score',
  'similarity_metric',
  'notes',
]);
const ALLOWED_SAFETY_KEYS = new Set([
  'passed',
  'warnings',
  'rejected_claims',
  'missing_information',
  'validation_details',
]);
const ALLOWED_SAFETY_DETAIL_KEYS = new Set([
  'image_quality_performed',
  'image_quality_status',
  'quality_gate_blocked',
  'visual_features_performed',
  'visual_features_reliability',
  'history_performed',
  'history_status',
  'comparison_performed',
  'comparison_status',
  'prohibited_claims_detected',
]);
const ALLOWED_FINAL_REPORT_KEYS = new Set([
  'report_version',
  'generated_deterministically',
  'educational_summary',
  'image_quality_status',
  'preprocessing_performed',
  'feature_analysis_status',
  'computational_findings',
  'historical_comparison',
  'reference_comparison',
  'unavailable_or_failed_items',
  'limitations',
  'recommended_next_step',
  'disclaimer',
]);
const ALLOWED_COMPUTATIONAL_FINDING_KEYS = new Set([
  'image_quality',
  'image_preprocessing',
  'visual_features',
]);
const VALID_OVERALL_QUALITY_STATUSES = new Set(['acceptable', 'fair', 'poor']);
const VALID_QUALITY_LEVELS = new Set(['good', 'warning', 'poor']);
const VALID_VISUAL_FEATURE_RELIABILITY = new Set([
  'experimental_computed',
  'unreliable_segmentation',
  'unavailable',
]);
const VALID_SEGMENTATION_STATUSES = new Set(['succeeded', 'unreliable', 'failed']);
const VALID_MEASUREMENT_STATUSES = new Set(['computed', 'low_confidence', 'unavailable']);
const VALID_COMPARISON_MEASUREMENT_STATUSES = new Set([
  'measured',
  'limited',
  'not_assessable',
  'unavailable',
]);
const SHA256_HEX_REGEX = /^[a-f0-9]{64}$/i;
const STRIPPED_SENSITIVE_RAW_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const STRIPPED_SENSITIVE_DATA_KEYS = new Set([
  // Storage & filesystem path variants
  'storagekey',
  'storagepath',
  'filepath',
  'absolutepath',
  'localpath',
  'diskpath',
  'fullpath',
  'internalpath',
  'realpath',
  'sourcefilepath',
  'path',
  // Identity & PII variants
  'userid',
  'previoususerid',
  'currentuserid',
  'email',
  'useremail',
  'password',
  'passwordhash',
  'passphrase',
  'sessionid',
  // Credentials, tokens, API keys, and auth headers
  'token',
  'authtoken',
  'accesstoken',
  'refreshtoken',
  'idtoken',
  'jwttoken',
  'jwt',
  'internalservicetoken',
  'xinternalservicetoken',
  'apikey',
  'xapikey',
  'geminiapikey',
  'authorization',
  'proxyauthorization',
  'cookie',
  'setcookie',
  'bearer',
  'clientsecret',
  'secret',
  'privatekey',
  'credentials',
  'credential',
  // Database & external connection strings
  'connectionstring',
  'mongodburi',
  'mongouri',
  'databaseurl',
  'dburi',
  'dburl',
  'redisurl',
  'dsn',
  // Raw image artifact payloads
  'artifacts',
  'previouspngb64',
  'currentpngb64',
  'alignedpngb64',
  'overlaypngb64',
  'differencepngb64',
  'compositepngb64',
]);

function normalizeSensitiveKey(key) {
  return String(key).toLowerCase().replace(/[_-]/g, '');
}

function isSensitiveDataKey(key) {
  const lower = String(key).toLowerCase();
  return (
    STRIPPED_SENSITIVE_RAW_KEYS.has(lower) ||
    STRIPPED_SENSITIVE_DATA_KEYS.has(normalizeSensitiveKey(lower))
  );
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function assertAllowedKeys(obj, allowedKeys, label, fail) {
  for (const key of Object.keys(obj)) {
    if (!allowedKeys.has(key)) {
      throw fail(`Analysis response contained unexpected ${label} field "${key}".`);
    }
  }
}

function assertBoundedString(value, maxLen, label, fail, { required = false } = {}) {
  if (value === null || value === undefined) {
    if (required) {
      throw fail(`Analysis response is missing required field "${label}".`);
    }
    return;
  }
  if (typeof value !== 'string') {
    throw fail(`Analysis response field "${label}" must be a string.`);
  }
  if (required && value.trim().length === 0) {
    throw fail(`Analysis response field "${label}" must not be empty.`);
  }
  if (value.length > maxLen) {
    throw fail(`Analysis response field "${label}" exceeds maximum permitted length.`);
  }
}

function assertBoundedStringArray(value, label, fail, { maxItems = MAX_AGENT_LIST_ITEMS, maxLen = MAX_AGENT_LIST_ITEM_LENGTH } = {}) {
  if (!Array.isArray(value)) {
    throw fail(`Analysis response field "${label}" must be an array.`);
  }
  if (value.length > maxItems) {
    throw fail(`Analysis response field "${label}" exceeds maximum item count.`);
  }
  for (const entry of value) {
    if (typeof entry !== 'string' || entry.length > maxLen) {
      throw fail(`Analysis response field "${label}" contains an invalid or oversized entry.`);
    }
  }
}

function assertBoundedPlainTree(
  value,
  label,
  fail,
  { depth = 0, maxDepth = 6, maxKeys = 60, maxArrayLen = 100, maxStringLen = 1500 } = {},
) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw fail(`Analysis response field "${label}" contains a non-finite number.`);
    }
    return;
  }
  if (typeof value === 'string') {
    if (value.length > maxStringLen) {
      throw fail(`Analysis response field "${label}" exceeds maximum permitted length.`);
    }
    return;
  }
  if (depth >= maxDepth) {
    throw fail(`Analysis response field "${label}" exceeds maximum nesting depth.`);
  }
  if (Array.isArray(value)) {
    if (value.length > maxArrayLen) {
      throw fail(`Analysis response field "${label}" exceeds maximum array length.`);
    }
    for (let i = 0; i < value.length; i += 1) {
      assertBoundedPlainTree(value[i], `${label}[${i}]`, fail, {
        depth: depth + 1,
        maxDepth,
        maxKeys,
        maxArrayLen,
        maxStringLen,
      });
    }
    return;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    if (keys.length > maxKeys) {
      throw fail(`Analysis response field "${label}" exceeds maximum key count.`);
    }
    for (const key of keys) {
      assertBoundedPlainTree(value[key], `${label}.${key}`, fail, {
        depth: depth + 1,
        maxDepth,
        maxKeys,
        maxArrayLen,
        maxStringLen,
      });
    }
    return;
  }
  throw fail(`Analysis response field "${label}" contains an unsupported value type.`);
}

function assertOptionalFiniteNumber(value, label, fail, { min = -Infinity, max = Infinity, nullable = true, integer = false } = {}) {
  if (value === undefined) return;
  if (value === null) {
    if (nullable) return;
    throw fail(`Analysis response field "${label}" must not be null.`);
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw fail(`Analysis response field "${label}" must be a finite number.`);
  }
  if (integer && !Number.isInteger(value)) {
    throw fail(`Analysis response field "${label}" must be an integer.`);
  }
  if (value < min || value > max) {
    throw fail(`Analysis response field "${label}" is out of permitted numeric range.`);
  }
}

function assertOptionalBoolean(value, label, fail, { required = false } = {}) {
  if (value === undefined || value === null) {
    if (required) {
      throw fail(`Analysis response field "${label}" must be a boolean.`);
    }
    if (value === null) {
      throw fail(`Analysis response field "${label}" must be a boolean.`);
    }
    return;
  }
  if (typeof value !== 'boolean') {
    throw fail(`Analysis response field "${label}" must be a boolean.`);
  }
}

function assertOptionalEnum(value, allowedSet, label, fail, { required = false, nullable = false } = {}) {
  if (value === undefined) {
    if (required) {
      throw fail(`Analysis response is missing required field "${label}".`);
    }
    return;
  }
  if (value === null) {
    if (nullable) return;
    throw fail(`Analysis response field "${label}" must not be null.`);
  }
  if (typeof value !== 'string' || !allowedSet.has(value)) {
    throw fail(`Analysis response field "${label}" contains an invalid value.`);
  }
}

function assertOptionalNumberTuple(value, expectedLen, label, fail, { min = -Infinity, max = Infinity, nullable = false } = {}) {
  if (value === undefined) return;
  if (value === null) {
    if (nullable) return;
    throw fail(`Analysis response field "${label}" must not be null.`);
  }
  if (!Array.isArray(value) || value.length !== expectedLen) {
    throw fail(`Analysis response field "${label}" must be an array of ${expectedLen} numbers.`);
  }
  for (let i = 0; i < value.length; i += 1) {
    assertOptionalFiniteNumber(value[i], `${label}[${i}]`, fail, { min, max, nullable: false });
  }
}

function assertOptionalSha256(value, label, fail, { nullable = true } = {}) {
  if (value === undefined) return;
  if (value === null) {
    if (nullable) return;
    throw fail(`Analysis response field "${label}" must not be null.`);
  }
  if (typeof value !== 'string' || !SHA256_HEX_REGEX.test(value)) {
    throw fail(`Analysis response field "${label}" must be a valid SHA-256 hex digest.`);
  }
}

function assertOptionalPlainObject(value, label, fail, { nullable = true } = {}) {
  if (value === undefined) return false;
  if (value === null) {
    if (nullable) return false;
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  if (!isPlainObject(value)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  return true;
}

function validateImageQualityObject(obj, label, fail) {
  if (!isPlainObject(obj)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertBoundedPlainTree(obj, label, fail, {
    maxDepth: 4,
    maxKeys: 30,
    maxArrayLen: 50,
    maxStringLen: 1500,
  });
  assertOptionalEnum(obj.overall_status, VALID_OVERALL_QUALITY_STATUSES, `${label}.overall_status`, fail, {
    required: true,
  });
  if (assertOptionalPlainObject(obj.blur, `${label}.blur`, fail)) {
    assertOptionalEnum(obj.blur.status, VALID_QUALITY_LEVELS, `${label}.blur.status`, fail);
    assertOptionalFiniteNumber(obj.blur.laplacian_variance, `${label}.blur.laplacian_variance`, fail, { min: 0, nullable: false });
    assertBoundedString(obj.blur.finding, 64, `${label}.blur.finding`, fail);
  }
  if (assertOptionalPlainObject(obj.brightness, `${label}.brightness`, fail)) {
    assertOptionalEnum(obj.brightness.status, VALID_QUALITY_LEVELS, `${label}.brightness.status`, fail);
    for (const k of ['mean', 'median', 'std']) {
      assertOptionalFiniteNumber(obj.brightness[k], `${label}.brightness.${k}`, fail, { min: 0, max: 255, nullable: false });
    }
    for (const k of ['min_value', 'max_value']) {
      assertOptionalFiniteNumber(obj.brightness[k], `${label}.brightness.${k}`, fail, { min: 0, max: 255, nullable: false, integer: true });
    }
    for (const k of ['underexposed_ratio', 'overexposed_ratio']) {
      assertOptionalFiniteNumber(obj.brightness[k], `${label}.brightness.${k}`, fail, { min: 0, max: 1, nullable: false });
    }
    assertBoundedString(obj.brightness.finding, 64, `${label}.brightness.finding`, fail);
  }
  if (assertOptionalPlainObject(obj.illumination, `${label}.illumination`, fail)) {
    assertOptionalEnum(obj.illumination.status, VALID_QUALITY_LEVELS, `${label}.illumination.status`, fail);
    assertOptionalFiniteNumber(obj.illumination.grid_rows, `${label}.illumination.grid_rows`, fail, { min: 1, nullable: false, integer: true });
    assertOptionalFiniteNumber(obj.illumination.grid_cols, `${label}.illumination.grid_cols`, fail, { min: 1, nullable: false, integer: true });
    if (obj.illumination.regional_means !== undefined) {
      if (!Array.isArray(obj.illumination.regional_means) || obj.illumination.regional_means.length > 50) {
        throw fail(`Analysis response field "${label}.illumination.regional_means" must be a bounded numeric array.`);
      }
      for (let i = 0; i < obj.illumination.regional_means.length; i += 1) {
        assertOptionalFiniteNumber(
          obj.illumination.regional_means[i],
          `${label}.illumination.regional_means[${i}]`,
          fail,
          { min: 0, max: 255, nullable: false },
        );
      }
    }
    for (const k of ['regional_mean_std', 'regional_mean_range', 'coefficient_of_variation']) {
      assertOptionalFiniteNumber(obj.illumination[k], `${label}.illumination.${k}`, fail, { min: 0, nullable: false });
    }
    assertBoundedString(obj.illumination.finding, 64, `${label}.illumination.finding`, fail);
  }
  if (obj.warnings !== undefined) {
    assertBoundedStringArray(obj.warnings, `${label}.warnings`, fail, { maxItems: 50 });
  }
  assertOptionalFiniteNumber(obj.analyzed_width, `${label}.analyzed_width`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.analyzed_height, `${label}.analyzed_height`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalBoolean(obj.downscaled_for_analysis, `${label}.downscaled_for_analysis`, fail);
  if (assertOptionalPlainObject(obj.thresholds_used, `${label}.thresholds_used`, fail)) {
    for (const [key, val] of Object.entries(obj.thresholds_used)) {
      if (isSensitiveDataKey(key)) continue;
      assertOptionalFiniteNumber(val, `${label}.thresholds_used.${key}`, fail, { min: 0, nullable: false });
    }
  }
  assertOptionalFiniteNumber(obj.processing_time_ms, `${label}.processing_time_ms`, fail, { min: 0, nullable: false });
  assertBoundedString(obj.disclaimer, MAX_AGENT_DISCLAIMER_LENGTH, `${label}.disclaimer`, fail);
}

function validateImagePreprocessingObject(obj, label, fail) {
  if (!isPlainObject(obj)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertBoundedPlainTree(obj, label, fail, {
    maxDepth: 4,
    maxKeys: 40,
    maxArrayLen: 20,
    maxStringLen: 256,
  });
  assertOptionalFiniteNumber(obj.original_width, `${label}.original_width`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.original_height, `${label}.original_height`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.original_channels, `${label}.original_channels`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.output_width, `${label}.output_width`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.output_height, `${label}.output_height`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.output_channels, `${label}.output_channels`, fail, { min: 1, nullable: false, integer: true });
  if (typeof obj.original_width !== 'number' || typeof obj.output_width !== 'number') {
    throw fail(`Analysis response field "${label}" is missing required image dimensions.`);
  }
  assertOptionalBoolean(obj.was_resized, `${label}.was_resized`, fail, { required: true });
  assertOptionalBoolean(obj.original_preserved, `${label}.original_preserved`, fail, { required: true });
  assertOptionalBoolean(obj.channel_order_converted, `${label}.channel_order_converted`, fail);
  for (const k of ['original_aspect_ratio', 'output_aspect_ratio', 'scale_factor']) {
    assertOptionalFiniteNumber(obj[k], `${label}.${k}`, fail, { min: 0, nullable: false });
  }
  assertOptionalFiniteNumber(obj.aspect_ratio_delta, `${label}.aspect_ratio_delta`, fail, { min: 0, nullable: false });
  assertOptionalFiniteNumber(obj.processing_time_ms, `${label}.processing_time_ms`, fail, { min: 0, nullable: false });
  for (const k of ['original_color_space', 'output_color_space', 'resize_strategy', 'interpolation', 'output_dtype']) {
    assertBoundedString(obj[k], 64, `${label}.${k}`, fail);
  }
  assertOptionalNumberTuple(obj.normalization_range, 2, `${label}.normalization_range`, fail);
  assertOptionalNumberTuple(obj.rgb_channel_means_normalized, 3, `${label}.rgb_channel_means_normalized`, fail, { min: 0, max: 1 });
  assertOptionalNumberTuple(obj.rgb_channel_stds_normalized, 3, `${label}.rgb_channel_stds_normalized`, fail, { min: 0 });
  if (assertOptionalPlainObject(obj.validation, `${label}.validation`, fail)) {
    assertBoundedString(obj.validation.detected_format, 32, `${label}.validation.detected_format`, fail);
    assertOptionalFiniteNumber(obj.validation.width, `${label}.validation.width`, fail, { min: 1, nullable: false, integer: true });
    assertOptionalFiniteNumber(obj.validation.height, `${label}.validation.height`, fail, { min: 1, nullable: false, integer: true });
    assertOptionalFiniteNumber(obj.validation.file_size_bytes, `${label}.validation.file_size_bytes`, fail, { min: 1, nullable: false, integer: true });
    assertOptionalSha256(obj.validation.sha256, `${label}.validation.sha256`, fail);
  }
}

function validateChannelStatsObject(value, label, fail) {
  if (!assertOptionalPlainObject(value, label, fail)) return;
  for (const k of ['mean', 'min_value', 'max_value']) {
    assertOptionalFiniteNumber(value[k], `${label}.${k}`, fail, { nullable: false });
  }
  assertOptionalFiniteNumber(value.std, `${label}.std`, fail, { min: 0, nullable: false });
}

function validateVisualFeaturesObject(obj, label, fail) {
  if (!isPlainObject(obj)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertBoundedPlainTree(obj, label, fail, {
    maxDepth: 5,
    maxKeys: 40,
    maxArrayLen: 50,
    maxStringLen: 1500,
  });
  assertOptionalEnum(
    obj.overall_reliability,
    VALID_VISUAL_FEATURE_RELIABILITY,
    `${label}.overall_reliability`,
    fail,
    { required: true },
  );
  if (assertOptionalPlainObject(obj.segmentation, `${label}.segmentation`, fail)) {
    assertOptionalEnum(obj.segmentation.status, VALID_SEGMENTATION_STATUSES, `${label}.segmentation.status`, fail, {
      required: true,
    });
    assertBoundedString(obj.segmentation.method, 64, `${label}.segmentation.method`, fail);
    assertOptionalBoolean(obj.segmentation.is_reliable, `${label}.segmentation.is_reliable`, fail);
    assertOptionalFiniteNumber(obj.segmentation.mask_pixel_count, `${label}.segmentation.mask_pixel_count`, fail, { min: 0, nullable: false, integer: true });
    assertOptionalFiniteNumber(obj.segmentation.image_area_fraction, `${label}.segmentation.image_area_fraction`, fail, { min: 0, max: 1, nullable: false });
    assertOptionalFiniteNumber(obj.segmentation.border_touch_fraction, `${label}.segmentation.border_touch_fraction`, fail, { min: 0, max: 1, nullable: false });
    assertOptionalFiniteNumber(obj.segmentation.foreground_background_delta_e, `${label}.segmentation.foreground_background_delta_e`, fail, { min: 0, nullable: true });
    assertOptionalFiniteNumber(obj.segmentation.competing_regions_detected, `${label}.segmentation.competing_regions_detected`, fail, { min: 0, nullable: false, integer: true });
    assertBoundedString(obj.segmentation.failure_reason, 500, `${label}.segmentation.failure_reason`, fail);
  }
  if (assertOptionalPlainObject(obj.asymmetry, `${label}.asymmetry`, fail)) {
    assertOptionalEnum(obj.asymmetry.status, VALID_MEASUREMENT_STATUSES, `${label}.asymmetry.status`, fail, {
      required: true,
    });
    assertBoundedString(obj.asymmetry.method, 64, `${label}.asymmetry.method`, fail);
    for (const k of ['horizontal_flip_asymmetry', 'vertical_flip_asymmetry', 'combined_asymmetry_index', 'principal_axis_angle_deg']) {
      assertOptionalFiniteNumber(obj.asymmetry[k], `${label}.asymmetry.${k}`, fail, { nullable: true });
    }
    assertBoundedString(obj.asymmetry.reason, 500, `${label}.asymmetry.reason`, fail);
  }
  if (assertOptionalPlainObject(obj.border, `${label}.border`, fail)) {
    assertOptionalEnum(obj.border.status, VALID_MEASUREMENT_STATUSES, `${label}.border.status`, fail, {
      required: true,
    });
    for (const k of ['contour_area_px2', 'perimeter_px', 'convex_hull_area_px2', 'convex_hull_perimeter_px', 'circularity', 'solidity', 'convexity']) {
      assertOptionalFiniteNumber(obj.border[k], `${label}.border.${k}`, fail, { min: 0, nullable: true });
    }
    assertBoundedString(obj.border.reason, 500, `${label}.border.reason`, fail);
  }
  if (assertOptionalPlainObject(obj.color_variation, `${label}.color_variation`, fail)) {
    assertOptionalEnum(obj.color_variation.status, VALID_MEASUREMENT_STATUSES, `${label}.color_variation.status`, fail, {
      required: true,
    });
    for (const ch of ['lab_l', 'lab_a', 'lab_b', 'hsv_saturation', 'hsv_value']) {
      validateChannelStatsObject(obj.color_variation[ch], `${label}.color_variation.${ch}`, fail);
    }
    assertOptionalFiniteNumber(obj.color_variation.hsv_hue_circular_mean_deg, `${label}.color_variation.hsv_hue_circular_mean_deg`, fail, { nullable: true });
    assertOptionalFiniteNumber(obj.color_variation.hsv_hue_circular_variance, `${label}.color_variation.hsv_hue_circular_variance`, fail, { min: 0, nullable: true });
    assertOptionalFiniteNumber(obj.color_variation.lab_color_spread_std, `${label}.color_variation.lab_color_spread_std`, fail, { min: 0, nullable: true });
    assertOptionalFiniteNumber(obj.color_variation.distinct_quantized_color_bins, `${label}.color_variation.distinct_quantized_color_bins`, fail, { min: 0, nullable: true, integer: true });
    assertBoundedString(obj.color_variation.reason, 500, `${label}.color_variation.reason`, fail);
  }
  if (assertOptionalPlainObject(obj.shape, `${label}.shape`, fail)) {
    assertOptionalEnum(obj.shape.status, VALID_MEASUREMENT_STATUSES, `${label}.shape.status`, fail, {
      required: true,
    });
    for (const k of ['bbox_x_px', 'bbox_y_px', 'bbox_width_px', 'bbox_height_px']) {
      assertOptionalFiniteNumber(obj.shape[k], `${label}.shape.${k}`, fail, { min: 0, nullable: true, integer: true });
    }
    for (const k of ['bbox_aspect_ratio', 'extent', 'equivalent_diameter_px', 'major_axis_px', 'minor_axis_px', 'elongation_ratio']) {
      assertOptionalFiniteNumber(obj.shape[k], `${label}.shape.${k}`, fail, { min: 0, nullable: true });
    }
    assertBoundedString(obj.shape.unit, 32, `${label}.shape.unit`, fail);
    assertBoundedString(obj.shape.reason, 500, `${label}.shape.reason`, fail);
  }
  if (assertOptionalPlainObject(obj.area, `${label}.area`, fail)) {
    assertOptionalEnum(obj.area.status, VALID_MEASUREMENT_STATUSES, `${label}.area.status`, fail, {
      required: true,
    });
    assertOptionalFiniteNumber(obj.area.pixel_area, `${label}.area.pixel_area`, fail, { min: 0, nullable: true, integer: true });
    assertOptionalFiniteNumber(obj.area.contour_area_px2, `${label}.area.contour_area_px2`, fail, { min: 0, nullable: true });
    assertOptionalFiniteNumber(obj.area.image_total_pixels, `${label}.area.image_total_pixels`, fail, { min: 0, nullable: false, integer: true });
    assertOptionalFiniteNumber(obj.area.image_area_fraction, `${label}.area.image_area_fraction`, fail, { min: 0, max: 1, nullable: true });
    assertBoundedString(obj.area.area_unit, 32, `${label}.area.area_unit`, fail);
    assertOptionalBoolean(obj.area.physical_scale_calibrated, `${label}.area.physical_scale_calibrated`, fail);
    // Safety invariant: never accept physical mm measurements without validated scale calibration.
    if (obj.area.physical_scale_calibrated !== true) {
      if (obj.area.physical_area_mm2 !== null && obj.area.physical_area_mm2 !== undefined) {
        throw fail(`Analysis response field "${label}.area.physical_area_mm2" must be null without calibration.`);
      }
      if (obj.area.physical_diameter_mm !== null && obj.area.physical_diameter_mm !== undefined) {
        throw fail(`Analysis response field "${label}.area.physical_diameter_mm" must be null without calibration.`);
      }
    }
    assertBoundedString(obj.area.calibration_note, 500, `${label}.area.calibration_note`, fail);
    assertBoundedString(obj.area.reason, 500, `${label}.area.reason`, fail);
  }
  if (obj.warnings !== undefined) {
    assertBoundedStringArray(obj.warnings, `${label}.warnings`, fail, { maxItems: 50 });
  }
  assertOptionalFiniteNumber(obj.analyzed_width, `${label}.analyzed_width`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(obj.analyzed_height, `${label}.analyzed_height`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalBoolean(obj.was_downscaled_for_analysis, `${label}.was_downscaled_for_analysis`, fail);
  assertOptionalFiniteNumber(obj.processing_time_ms, `${label}.processing_time_ms`, fail, { min: 0, nullable: false });
  assertBoundedString(obj.disclaimer, MAX_AGENT_DISCLAIMER_LENGTH, `${label}.disclaimer`, fail);
}

function validateComparisonQualitySummary(value, label, fail) {
  if (!assertOptionalPlainObject(value, label, fail)) return;
  assertBoundedString(value.record_id, MAX_AGENT_SHORT_STR_LENGTH, `${label}.record_id`, fail, { required: true });
  assertOptionalEnum(value.overall_status, VALID_OVERALL_QUALITY_STATUSES, `${label}.overall_status`, fail, {
    required: true,
  });
  for (const k of ['blur_status', 'brightness_status', 'illumination_status', 'detected_format']) {
    assertBoundedString(value[k], 64, `${label}.${k}`, fail);
  }
  assertOptionalFiniteNumber(value.blur_variance, `${label}.blur_variance`, fail, { min: 0, nullable: false });
  assertOptionalFiniteNumber(value.brightness_mean, `${label}.brightness_mean`, fail, { min: 0, max: 255, nullable: false });
  assertOptionalFiniteNumber(value.width, `${label}.width`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalFiniteNumber(value.height, `${label}.height`, fail, { min: 1, nullable: false, integer: true });
  assertOptionalSha256(value.sha256, `${label}.sha256`, fail, { nullable: false });
  if (value.warnings !== undefined) {
    assertBoundedStringArray(value.warnings, `${label}.warnings`, fail, { maxItems: 50 });
  }
}

function validateLongitudinalDetailsObject(obj, { lesionId, previousRecordId, currentRecordId }, label, fail) {
  if (!isPlainObject(obj)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertBoundedPlainTree(obj, label, fail, {
    maxDepth: 5,
    maxKeys: 40,
    maxArrayLen: 100,
    maxStringLen: 1500,
  });
  if (obj.lesion_id !== undefined && obj.lesion_id !== lesionId) {
    throw fail(`Analysis response field "${label}.lesion_id" did not match the authorized request.`);
  }
  if (obj.previous_record_id !== undefined && obj.previous_record_id !== previousRecordId) {
    throw fail(`Analysis response field "${label}.previous_record_id" did not match the request.`);
  }
  if (obj.current_record_id !== undefined && obj.current_record_id !== currentRecordId) {
    throw fail(`Analysis response field "${label}.current_record_id" did not match the request.`);
  }
  if (obj.user_confirmed_same_lesion !== undefined && obj.user_confirmed_same_lesion !== true) {
    throw fail(`Analysis response field "${label}.user_confirmed_same_lesion" must be true.`);
  }
  assertBoundedString(obj.comparison_id, MAX_AGENT_SHORT_STR_LENGTH, `${label}.comparison_id`, fail);
  assertBoundedString(obj.comparison_timestamp, 64, `${label}.comparison_timestamp`, fail);
  assertOptionalEnum(obj.reliability, VALID_RELIABILITY_VALUES, `${label}.reliability`, fail);
  for (const arrKey of ['reliability_reasons', 'unavailable_measurements', 'warnings', 'limitations']) {
    if (obj[arrKey] !== undefined) {
      assertBoundedStringArray(obj[arrKey], `${label}.${arrKey}`, fail);
    }
  }
  assertBoundedString(obj.disclaimer, MAX_AGENT_DISCLAIMER_LENGTH, `${label}.disclaimer`, fail);
  validateComparisonQualitySummary(obj.previous_image_quality, `${label}.previous_image_quality`, fail);
  validateComparisonQualitySummary(obj.current_image_quality, `${label}.current_image_quality`, fail);
  if (assertOptionalPlainObject(obj.alignment, `${label}.alignment`, fail)) {
    assertOptionalEnum(obj.alignment.status, VALID_ALIGNMENT_STATUSES, `${label}.alignment.status`, fail, {
      required: true,
    });
    assertBoundedString(obj.alignment.method, 64, `${label}.alignment.method`, fail);
    assertOptionalBoolean(obj.alignment.is_reliable, `${label}.alignment.is_reliable`, fail);
    for (const k of ['keypoints_previous', 'keypoints_current', 'good_matches', 'inlier_matches']) {
      assertOptionalFiniteNumber(obj.alignment[k], `${label}.alignment.${k}`, fail, { min: 0, nullable: false, integer: true });
    }
    assertOptionalFiniteNumber(obj.alignment.inlier_ratio, `${label}.alignment.inlier_ratio`, fail, { min: 0, max: 1, nullable: true });
    for (const k of ['estimated_scale_ratio', 'estimated_rotation_deg', 'aspect_ratio_distortion', 'corner_area_ratio']) {
      assertOptionalFiniteNumber(obj.alignment[k], `${label}.alignment.${k}`, fail, { nullable: true });
    }
    assertOptionalNumberTuple(obj.alignment.estimated_translation_px, 2, `${label}.alignment.estimated_translation_px`, fail, { nullable: true });
    assertBoundedString(obj.alignment.reason, 500, `${label}.alignment.reason`, fail);
    if (obj.alignment.warnings !== undefined) {
      assertBoundedStringArray(obj.alignment.warnings, `${label}.alignment.warnings`, fail, { maxItems: 50 });
    }
    assertBoundedString(obj.alignment.note, 500, `${label}.alignment.note`, fail);
  }
  if (assertOptionalPlainObject(obj.detected_differences, `${label}.detected_differences`, fail)) {
    for (const bk of ['scale_difference_detected', 'resolution_difference_detected', 'lighting_difference_detected']) {
      assertOptionalBoolean(obj.detected_differences[bk], `${label}.detected_differences.${bk}`, fail);
    }
    if (obj.detected_differences.summary_observations !== undefined) {
      assertBoundedStringArray(
        obj.detected_differences.summary_observations,
        `${label}.detected_differences.summary_observations`,
        fail,
      );
    }
    if (assertOptionalPlainObject(obj.detected_differences.color_difference, `${label}.detected_differences.color_difference`, fail)) {
      const cd = obj.detected_differences.color_difference;
      assertOptionalEnum(
        cd.status,
        VALID_COMPARISON_MEASUREMENT_STATUSES,
        `${label}.detected_differences.color_difference.status`,
        fail,
        { required: true },
      );
      for (const k of [
        'global_luminance_delta_l',
        'global_color_shift_delta_e',
        'region_mean_delta_l',
        'region_mean_delta_a',
        'region_mean_delta_b',
        'region_mean_delta_e',
        'normalized_difference_mean_delta_e',
        'normalized_difference_p95_delta_e',
      ]) {
        assertOptionalFiniteNumber(cd[k], `${label}.detected_differences.color_difference.${k}`, fail, { nullable: true });
      }
      assertOptionalFiniteNumber(
        cd.high_difference_pixel_fraction,
        `${label}.detected_differences.color_difference.high_difference_pixel_fraction`,
        fail,
        { min: 0, max: 1, nullable: true },
      );
      assertOptionalBoolean(cd.lighting_compensation_applied, `${label}.detected_differences.color_difference.lighting_compensation_applied`, fail);
      assertOptionalBoolean(cd.background_reference_used, `${label}.detected_differences.color_difference.background_reference_used`, fail);
      assertBoundedString(cd.reason, 500, `${label}.detected_differences.color_difference.reason`, fail);
      assertBoundedString(cd.note, 500, `${label}.detected_differences.color_difference.note`, fail);
    }
    if (assertOptionalPlainObject(obj.detected_differences.shape_boundary_difference, `${label}.detected_differences.shape_boundary_difference`, fail)) {
      const sd = obj.detected_differences.shape_boundary_difference;
      assertOptionalEnum(
        sd.status,
        VALID_COMPARISON_MEASUREMENT_STATUSES,
        `${label}.detected_differences.shape_boundary_difference.status`,
        fail,
        { required: true },
      );
      assertBoundedString(sd.previous_segmentation_status, 64, `${label}.detected_differences.shape_boundary_difference.previous_segmentation_status`, fail);
      assertBoundedString(sd.current_segmentation_status, 64, `${label}.detected_differences.shape_boundary_difference.current_segmentation_status`, fail);
      for (const k of [
        'previous_area_px2',
        'current_area_px2',
        'aligned_area_ratio',
        'previous_circularity',
        'current_circularity',
        'circularity_delta',
        'previous_solidity',
        'current_solidity',
        'solidity_delta',
        'previous_aspect_ratio',
        'current_aspect_ratio',
        'aspect_ratio_delta',
        'previous_preprocess_scale',
        'current_preprocess_scale',
      ]) {
        assertOptionalFiniteNumber(sd[k], `${label}.detected_differences.shape_boundary_difference.${k}`, fail, { nullable: true });
      }
      assertOptionalFiniteNumber(
        sd.mask_iou_after_alignment,
        `${label}.detected_differences.shape_boundary_difference.mask_iou_after_alignment`,
        fail,
        { min: 0, max: 1, nullable: true },
      );
      assertOptionalBoolean(sd.mask_clipped_after_alignment, `${label}.detected_differences.shape_boundary_difference.mask_clipped_after_alignment`, fail);
      assertBoundedString(sd.unit, 64, `${label}.detected_differences.shape_boundary_difference.unit`, fail);
      assertBoundedString(sd.reason, 500, `${label}.detected_differences.shape_boundary_difference.reason`, fail);
      assertBoundedString(sd.note, 500, `${label}.detected_differences.shape_boundary_difference.note`, fail);
    }
  }
}

function sanitizeBoundedPlainData(value, { depth = 0, maxDepth = 6, maxKeys = 60, maxArrayLen = 100, maxStringLen = 1500 } = {}) {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === 'string') {
    return value.slice(0, maxStringLen);
  }
  if (depth >= maxDepth) {
    return null;
  }
  if (Array.isArray(value)) {
    return value.slice(0, maxArrayLen).map((item) =>
      sanitizeBoundedPlainData(item, { depth: depth + 1, maxDepth, maxKeys, maxArrayLen, maxStringLen }),
    );
  }
  if (isPlainObject(value)) {
    const out = {};
    let count = 0;
    for (const [key, entry] of Object.entries(value)) {
      if (count >= maxKeys) break;
      if (isSensitiveDataKey(key)) continue;
      out[key] = sanitizeBoundedPlainData(entry, {
        depth: depth + 1,
        maxDepth,
        maxKeys,
        maxArrayLen,
        maxStringLen,
      });
      count += 1;
    }
    return out;
  }
  return null;
}
const DEFAULT_EDUCATIONAL_DISCLAIMER =
  'DermaGuard AI is strictly an educational skin-lesion risk-awareness system and is NOT a medical device. It does not diagnose skin cancer, classify lesions as benign or malignant, generate clinical ABCD scores, or estimate physical dimensions without validated scale calibration. Consult a qualified healthcare professional or dermatologist for any concerning skin lesion.';
const DEFAULT_AGENT_ANALYSIS_REQUEST =
  'Assess the current uploaded skin lesion photograph, retrieve authorized historical records for this lesion, compare the current photograph against the explicitly confirmed previous photograph, run safety validation, and produce an educational non-diagnostic report.';
const CONTROL_CHARS_REPLACE_REGEX = /[\x00-\x1f\x7f]+/g;

function buildSafeHistorySummary(record) {
  const parts = [];
  const label = record.isOriginal ? 'Original baseline photograph.' : 'Follow-up lesion photograph.';
  parts.push(label);

  const cleanedNotes =
    typeof record.notes === 'string'
      ? record.notes.replace(CONTROL_CHARS_REPLACE_REGEX, ' ').trim()
      : '';
  if (cleanedNotes) {
    parts.push(`Notes: ${cleanedNotes.slice(0, 180)}`);
  }

  const qualityStatus =
    typeof record.imageQuality?.overall_status === 'string'
      ? record.imageQuality.overall_status.trim().toLowerCase()
      : '';
  if (qualityStatus) {
    parts.push(`Quality: ${qualityStatus}.`);
  }

  return parts.join(' ').slice(0, 300);
}

function normalizeQualityStatus(value) {
  if (typeof value !== 'string') {
    return null;
  }
  const trimmed = value.trim().slice(0, 32);
  return trimmed || null;
}

async function buildAuthorizedHistoryRecords({
  allRecords,
  previousRecordId,
  currentRecordId,
  storageService,
}) {
  // Prioritize the explicitly selected previous/current records, then newest remaining records.
  const selected = [];
  const rest = [];
  for (const rec of allRecords) {
    if (rec.recordId === currentRecordId || rec.recordId === previousRecordId) {
      selected.push(rec);
    } else {
      rest.push(rec);
    }
  }

  const hasPrev = selected.some((rec) => rec.recordId === previousRecordId);
  const hasCurr = selected.some((rec) => rec.recordId === currentRecordId);
  if (!hasPrev || !hasCurr) {
    throw new ApiError({
      statusCode: HTTP_STATUS.NOT_FOUND,
      code: 'RECORD_NOT_FOUND',
      message:
        'Both selected image records must exist in lesion history, belong to your account, and belong to this lesion.',
    });
  }

  const bounded = [...selected, ...rest].slice(0, MAX_AGENT_HISTORY_RECORDS);

  const historyItems = await Promise.all(
    bounded.map(async (rec) => {
      const imageAvailable =
        rec.recordId === currentRecordId || rec.recordId === previousRecordId
          ? true
          : await storageService.exists(rec.imageReference?.storageKey);

      const sha256 =
        typeof rec.imageReference?.sha256 === 'string' &&
        /^[a-f0-9]{64}$/i.test(rec.imageReference.sha256)
          ? rec.imageReference.sha256.toLowerCase()
          : null;

      return {
        user_id: String(rec.userId),
        lesion_id: rec.lesionId,
        record_id: rec.recordId,
        recorded_at: rec.uploadTimestamp
          ? new Date(rec.uploadTimestamp).toISOString()
          : new Date(0).toISOString(),
        summary: buildSafeHistorySummary(rec),
        image_sha256: sha256,
        quality_status: normalizeQualityStatus(rec.imageQuality?.overall_status),
        image_available: Boolean(imageAvailable),
      };
    }),
  );

  // Defensively ensure serialized JSON stays within Python's 65536-byte limit while
  // strictly preserving the required selected previous/current records.
  while (
    historyItems.length > selected.length &&
    Buffer.byteLength(JSON.stringify(historyItems), 'utf8') > MAX_AGENT_HISTORY_BYTES
  ) {
    historyItems.pop();
  }

  if (Buffer.byteLength(JSON.stringify(historyItems), 'utf8') > MAX_AGENT_HISTORY_BYTES) {
    throw new ApiError({
      statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
      code: 'HISTORY_CONTEXT_TOO_LARGE',
      message: 'Required historical metadata exceeds the maximum permitted size limit.',
    });
  }

  return historyItems;
}

function validateHistoryBlock(history, lesionId, label, fail) {
  if (!isPlainObject(history)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertAllowedKeys(history, ALLOWED_HISTORY_RESULT_KEYS, label, fail);
  if (!VALID_HISTORY_STATUSES.has(history.status)) {
    throw fail(`Analysis response field "${label}.status" is invalid.`);
  }
  assertBoundedString(history.message, MAX_AGENT_LIST_ITEM_LENGTH, `${label}.message`, fail);
  assertBoundedString(history.source, MAX_AGENT_SHORT_STR_LENGTH, `${label}.source`, fail);
  if (
    typeof history.lesion_id !== 'string' ||
    history.lesion_id.trim().length === 0 ||
    history.lesion_id !== lesionId
  ) {
    throw fail(`Analysis ${label} lesion identifier did not match the authorized request.`);
  }
  if (
    history.rejected_count !== undefined &&
    (typeof history.rejected_count !== 'number' ||
      !Number.isInteger(history.rejected_count) ||
      history.rejected_count < 0)
  ) {
    throw fail(`Analysis response field "${label}.rejected_count" is invalid.`);
  }
  if (!Array.isArray(history.records) || history.records.length > MAX_AGENT_HISTORY_RECORDS) {
    throw fail(`Analysis response field "${label}.records" is invalid or oversized.`);
  }
  for (const item of history.records) {
    if (!isPlainObject(item)) {
      throw fail(`Analysis response field "${label}.records" contains a non-object entry.`);
    }
    assertAllowedKeys(item, ALLOWED_HISTORY_ITEM_KEYS, `${label}.records[]`, fail);
    assertBoundedString(item.record_id, MAX_AGENT_SHORT_STR_LENGTH, `${label}.records[].record_id`, fail, {
      required: true,
    });
    assertBoundedString(item.recorded_at, 64, `${label}.records[].recorded_at`, fail, {
      required: true,
    });
    assertBoundedString(item.summary, 500, `${label}.records[].summary`, fail);
    assertBoundedString(item.image_sha256, 64, `${label}.records[].image_sha256`, fail);
    assertBoundedString(item.quality_status, 32, `${label}.records[].quality_status`, fail);
    if (
      item.lesion_id !== null &&
      item.lesion_id !== undefined &&
      item.lesion_id !== lesionId
    ) {
      throw fail(`Analysis ${label} record lesion identifier did not match the authorized request.`);
    }
    if (item.image_available !== undefined && typeof item.image_available !== 'boolean') {
      throw fail(`Analysis response field "${label}.records[].image_available" must be a boolean.`);
    }
  }
}

function validateComparisonBlock(cmp, { lesionId, previousRecordId, currentRecordId }, label, fail) {
  if (!isPlainObject(cmp)) {
    throw fail(`Analysis response field "${label}" must be an object.`);
  }
  assertAllowedKeys(cmp, ALLOWED_COMPARISON_RESULT_KEYS, label, fail);
  if (!VALID_COMPARISON_STATUSES.has(cmp.status)) {
    throw fail(`Analysis response field "${label}.status" is invalid.`);
  }
  assertBoundedString(cmp.method, MAX_AGENT_SHORT_STR_LENGTH, `${label}.method`, fail);
  assertBoundedString(cmp.reference_source, MAX_AGENT_SHORT_STR_LENGTH, `${label}.reference_source`, fail);
  assertBoundedString(cmp.message, MAX_AGENT_LIST_ITEM_LENGTH, `${label}.message`, fail);
  assertBoundedString(cmp.comparison_id, MAX_AGENT_SHORT_STR_LENGTH, `${label}.comparison_id`, fail);
  if (
    cmp.reliability !== null &&
    cmp.reliability !== undefined &&
    !VALID_RELIABILITY_VALUES.has(cmp.reliability)
  ) {
    throw fail(`Analysis response field "${label}.reliability" is invalid.`);
  }
  if (cmp.limitations !== undefined) {
    assertBoundedStringArray(cmp.limitations, `${label}.limitations`, fail);
  }
  if (cmp.matches !== undefined) {
    if (!Array.isArray(cmp.matches) || cmp.matches.length > 20) {
      throw fail(`Analysis response field "${label}.matches" is invalid or oversized.`);
    }
    for (const m of cmp.matches) {
      if (!isPlainObject(m)) {
        throw fail(`Analysis response field "${label}.matches" contains a non-object entry.`);
      }
      assertAllowedKeys(m, ALLOWED_REF_MATCH_KEYS, `${label}.matches[]`, fail);
      assertBoundedString(m.reference_id, MAX_AGENT_SHORT_STR_LENGTH, `${label}.matches[].reference_id`, fail, {
        required: true,
      });
      if (typeof m.similarity_score !== 'number' || !Number.isFinite(m.similarity_score)) {
        throw fail(`Analysis response field "${label}.matches[].similarity_score" is invalid.`);
      }
      assertBoundedString(m.similarity_metric, MAX_AGENT_SHORT_STR_LENGTH, `${label}.matches[].similarity_metric`, fail, {
        required: true,
      });
      assertBoundedString(m.notes, 500, `${label}.matches[].notes`, fail);
    }
  }
  if (cmp.longitudinal_details !== null && cmp.longitudinal_details !== undefined) {
    validateLongitudinalDetailsObject(
      cmp.longitudinal_details,
      { lesionId, previousRecordId, currentRecordId },
      `${label}.longitudinal_details`,
      fail,
    );
  }

  // For longitudinal analysis, require exact non-empty identity matches (never accept null/missing).
  if (typeof cmp.lesion_id !== 'string' || cmp.lesion_id.trim().length === 0 || cmp.lesion_id !== lesionId) {
    throw fail(`Analysis ${label} lesion identifier was missing or did not match the authorized request.`);
  }
  if (
    typeof cmp.previous_record_id !== 'string' ||
    cmp.previous_record_id.trim().length === 0 ||
    cmp.previous_record_id !== previousRecordId
  ) {
    throw fail(`Analysis ${label} previous record identifier was missing or did not match the request.`);
  }
  if (
    typeof cmp.current_record_id !== 'string' ||
    cmp.current_record_id.trim().length === 0 ||
    cmp.current_record_id !== currentRecordId
  ) {
    throw fail(`Analysis ${label} current record identifier was missing or did not match the request.`);
  }
}

function validateAgentAnalyzeResponseContract(
  result,
  { lesionId, previousRecordId, currentRecordId },
) {
  const fail = (message) =>
    new ApiError({
      statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
      code: 'INVALID_AGENT_RESPONSE',
      message,
    });

  if (!isPlainObject(result)) {
    throw fail('Analysis service returned an empty or malformed response.');
  }
  assertAllowedKeys(result, ALLOWED_AGENT_TOP_LEVEL_KEYS, 'top-level', fail);

  assertBoundedString(result.request_id, MAX_AGENT_SHORT_STR_LENGTH, 'request_id', fail);
  if (!VALID_COMPLETION_STATUSES.has(result.completion_status)) {
    throw fail('Analysis service returned an invalid completion status.');
  }
  assertBoundedString(result.agent_summary, MAX_AGENT_SUMMARY_LENGTH, 'agent_summary', fail);
  assertBoundedString(result.prompt_version, 64, 'prompt_version', fail);
  assertBoundedString(result.disclaimer, MAX_AGENT_DISCLAIMER_LENGTH, 'disclaimer', fail);

  if (result.iterations !== undefined && (typeof result.iterations !== 'number' || !Number.isInteger(result.iterations) || result.iterations < 0)) {
    throw fail('Analysis service returned an invalid iteration count.');
  }
  if (result.tools_selected !== undefined) {
    assertBoundedStringArray(result.tools_selected, 'tools_selected', fail, { maxItems: 50, maxLen: 64 });
  }
  if (result.tools_executed !== undefined) {
    assertBoundedStringArray(result.tools_executed, 'tools_executed', fail, { maxItems: 50, maxLen: 64 });
  }
  if (result.missing_information !== undefined) {
    assertBoundedStringArray(result.missing_information, 'missing_information', fail);
  }
  if (result.warnings !== undefined) {
    assertBoundedStringArray(result.warnings, 'warnings', fail);
  }
  if (result.tool_execution_history !== undefined) {
    if (!Array.isArray(result.tool_execution_history) || result.tool_execution_history.length > MAX_AGENT_LIST_ITEMS) {
      throw fail('Analysis response field "tool_execution_history" is invalid or oversized.');
    }
    for (const entry of result.tool_execution_history) {
      if (!isPlainObject(entry)) {
        throw fail('Analysis response field "tool_execution_history" contains a non-object entry.');
      }
      assertAllowedKeys(entry, ALLOWED_TOOL_EXEC_KEYS, 'tool_execution_history[]', fail);
      assertBoundedString(entry.tool_name, 64, 'tool_execution_history[].tool_name', fail, { required: true });
      if (!VALID_TOOL_EXEC_STATUSES.has(entry.status)) {
        throw fail('Analysis response field "tool_execution_history[].status" is invalid.');
      }
      if (typeof entry.duration_ms !== 'number' || !Number.isFinite(entry.duration_ms) || entry.duration_ms < 0) {
        throw fail('Analysis response field "tool_execution_history[].duration_ms" is invalid.');
      }
      assertBoundedString(entry.error_code, 64, 'tool_execution_history[].error_code', fail);
      assertBoundedString(entry.message, MAX_AGENT_LIST_ITEM_LENGTH, 'tool_execution_history[].message', fail);
    }
  }

  if (result.image_quality !== null && result.image_quality !== undefined) {
    validateImageQualityObject(result.image_quality, 'image_quality', fail);
  }
  if (result.image_preprocessing !== null && result.image_preprocessing !== undefined) {
    validateImagePreprocessingObject(result.image_preprocessing, 'image_preprocessing', fail);
  }
  if (result.visual_features !== null && result.visual_features !== undefined) {
    validateVisualFeaturesObject(result.visual_features, 'visual_features', fail);
  }

  if (!isPlainObject(result.safety_validation) || typeof result.safety_validation.passed !== 'boolean') {
    throw fail('Analysis service returned malformed safety validation metadata.');
  }
  assertAllowedKeys(result.safety_validation, ALLOWED_SAFETY_KEYS, 'safety_validation', fail);
  if (result.safety_validation.warnings !== undefined) {
    assertBoundedStringArray(result.safety_validation.warnings, 'safety_validation.warnings', fail);
  }
  if (result.safety_validation.rejected_claims !== undefined) {
    assertBoundedStringArray(result.safety_validation.rejected_claims, 'safety_validation.rejected_claims', fail);
  }
  if (result.safety_validation.missing_information !== undefined) {
    assertBoundedStringArray(result.safety_validation.missing_information, 'safety_validation.missing_information', fail);
  }
  if (result.safety_validation.validation_details !== undefined) {
    if (!isPlainObject(result.safety_validation.validation_details)) {
      throw fail('Analysis response field "safety_validation.validation_details" must be an object.');
    }
    assertAllowedKeys(
      result.safety_validation.validation_details,
      ALLOWED_SAFETY_DETAIL_KEYS,
      'safety_validation.validation_details',
      fail,
    );
    const details = result.safety_validation.validation_details;
    for (const boolKey of [
      'image_quality_performed',
      'quality_gate_blocked',
      'visual_features_performed',
      'history_performed',
      'comparison_performed',
    ]) {
      if (details[boolKey] !== undefined && typeof details[boolKey] !== 'boolean') {
        throw fail(`Analysis response field "safety_validation.validation_details.${boolKey}" must be a boolean.`);
      }
    }
    for (const strKey of [
      'image_quality_status',
      'visual_features_reliability',
      'history_status',
      'comparison_status',
    ]) {
      assertBoundedString(
        details[strKey],
        64,
        `safety_validation.validation_details.${strKey}`,
        fail,
      );
    }
    if (
      details.prohibited_claims_detected !== undefined &&
      (typeof details.prohibited_claims_detected !== 'number' ||
        !Number.isInteger(details.prohibited_claims_detected) ||
        details.prohibited_claims_detected < 0)
    ) {
      throw fail(
        'Analysis response field "safety_validation.validation_details.prohibited_claims_detected" must be a non-negative integer.',
      );
    }
  }

  // Completed longitudinal analyses must carry both history and comparison evidence blocks.
  if (result.completion_status === 'completed') {
    if (!isPlainObject(result.historical_records)) {
      throw fail('Completed longitudinal analysis must include historical_records.');
    }
    if (!isPlainObject(result.lesion_comparison)) {
      throw fail('Completed longitudinal analysis must include lesion_comparison.');
    }
  }

  if (result.historical_records !== null && result.historical_records !== undefined) {
    validateHistoryBlock(result.historical_records, lesionId, 'historical_records', fail);
  }

  if (result.lesion_comparison !== null && result.lesion_comparison !== undefined) {
    validateComparisonBlock(
      result.lesion_comparison,
      { lesionId, previousRecordId, currentRecordId },
      'lesion_comparison',
      fail,
    );
  }

  if (result.final_report !== null && result.final_report !== undefined) {
    if (!isPlainObject(result.final_report)) {
      throw fail('Analysis response field "final_report" must be an object.');
    }
    assertAllowedKeys(result.final_report, ALLOWED_FINAL_REPORT_KEYS, 'final_report', fail);
    assertBoundedString(result.final_report.report_version, 32, 'final_report.report_version', fail);
    if (
      result.final_report.generated_deterministically !== undefined &&
      typeof result.final_report.generated_deterministically !== 'boolean'
    ) {
      throw fail('Analysis response field "final_report.generated_deterministically" must be a boolean.');
    }
    if (
      result.final_report.preprocessing_performed !== undefined &&
      typeof result.final_report.preprocessing_performed !== 'boolean'
    ) {
      throw fail('Analysis response field "final_report.preprocessing_performed" must be a boolean.');
    }
    assertBoundedString(
      result.final_report.educational_summary,
      MAX_AGENT_SUMMARY_LENGTH,
      'final_report.educational_summary',
      fail,
    );
    assertBoundedString(result.final_report.image_quality_status, 32, 'final_report.image_quality_status', fail);
    assertBoundedString(result.final_report.feature_analysis_status, 64, 'final_report.feature_analysis_status', fail);
    assertBoundedString(
      result.final_report.recommended_next_step,
      MAX_AGENT_LIST_ITEM_LENGTH,
      'final_report.recommended_next_step',
      fail,
    );
    assertBoundedString(result.final_report.disclaimer, MAX_AGENT_DISCLAIMER_LENGTH, 'final_report.disclaimer', fail);
    if (
      result.final_report.computational_findings !== undefined &&
      !isPlainObject(result.final_report.computational_findings)
    ) {
      throw fail('Analysis response field "final_report.computational_findings" must be an object.');
    }
    if (result.final_report.computational_findings) {
      assertAllowedKeys(
        result.final_report.computational_findings,
        ALLOWED_COMPUTATIONAL_FINDING_KEYS,
        'final_report.computational_findings',
        fail,
      );
      const cf = result.final_report.computational_findings;
      if (cf.image_quality !== null && cf.image_quality !== undefined) {
        validateImageQualityObject(cf.image_quality, 'final_report.computational_findings.image_quality', fail);
      }
      if (cf.image_preprocessing !== null && cf.image_preprocessing !== undefined) {
        validateImagePreprocessingObject(
          cf.image_preprocessing,
          'final_report.computational_findings.image_preprocessing',
          fail,
        );
      }
      if (cf.visual_features !== null && cf.visual_features !== undefined) {
        validateVisualFeaturesObject(
          cf.visual_features,
          'final_report.computational_findings.visual_features',
          fail,
        );
      }
    }
    if (result.final_report.unavailable_or_failed_items !== undefined) {
      assertBoundedStringArray(
        result.final_report.unavailable_or_failed_items,
        'final_report.unavailable_or_failed_items',
        fail,
      );
    }
    if (result.final_report.limitations !== undefined) {
      assertBoundedStringArray(result.final_report.limitations, 'final_report.limitations', fail);
    }
    if (
      result.final_report.historical_comparison !== null &&
      result.final_report.historical_comparison !== undefined
    ) {
      validateHistoryBlock(
        result.final_report.historical_comparison,
        lesionId,
        'final_report.historical_comparison',
        fail,
      );
    }
    if (
      result.final_report.reference_comparison !== null &&
      result.final_report.reference_comparison !== undefined
    ) {
      validateComparisonBlock(
        result.final_report.reference_comparison,
        { lesionId, previousRecordId, currentRecordId },
        'final_report.reference_comparison',
        fail,
      );
    }
  }
}

function sanitizeHistoryPayload(history) {
  if (!isPlainObject(history)) {
    return null;
  }
  const records = Array.isArray(history.records)
    ? history.records.map((rec) => ({
        record_id: rec.record_id,
        recorded_at: rec.recorded_at,
        summary: rec.summary,
        image_sha256: rec.image_sha256 ?? null,
        quality_status: rec.quality_status ?? null,
        lesion_id: rec.lesion_id ?? null,
        image_available: Boolean(rec.image_available),
      }))
    : [];
  return {
    status: history.status,
    records,
    message: history.message || '',
    source: 'authorized_lesion_history',
    lesion_id: history.lesion_id ?? null,
    rejected_count: typeof history.rejected_count === 'number' ? history.rejected_count : 0,
  };
}

function sanitizeComparisonPayload(cmp) {
  if (!isPlainObject(cmp)) {
    return null;
  }
  return {
    status: cmp.status,
    method: cmp.method ?? null,
    reference_source: cmp.reference_source ?? null,
    matches: Array.isArray(cmp.matches)
      ? cmp.matches.map((m) => ({
          reference_id: m.reference_id,
          similarity_score: m.similarity_score,
          similarity_metric: m.similarity_metric,
          notes: m.notes || '',
        }))
      : [],
    limitations: Array.isArray(cmp.limitations) ? cmp.limitations : [],
    message: cmp.message || '',
    reliability: cmp.reliability ?? null,
    comparison_id: cmp.comparison_id ?? null,
    lesion_id: cmp.lesion_id ?? null,
    previous_record_id: cmp.previous_record_id ?? null,
    current_record_id: cmp.current_record_id ?? null,
    longitudinal_details: cmp.longitudinal_details
      ? sanitizeBoundedPlainData(cmp.longitudinal_details)
      : null,
  };
}

function sanitizeSafetyPayload(safety) {
  const details = isPlainObject(safety.validation_details) ? safety.validation_details : {};
  const allowlistedDetails = {};
  for (const key of ALLOWED_SAFETY_DETAIL_KEYS) {
    if (Object.hasOwn(details, key)) {
      allowlistedDetails[key] = sanitizeBoundedPlainData(details[key], { maxDepth: 1 });
    }
  }
  return {
    passed: safety.passed,
    warnings: Array.isArray(safety.warnings) ? safety.warnings : [],
    rejected_claims: Array.isArray(safety.rejected_claims) ? safety.rejected_claims : [],
    missing_information: Array.isArray(safety.missing_information)
      ? safety.missing_information
      : [],
    validation_details: allowlistedDetails,
  };
}

function sanitizeFinalReportPayload(rawReport) {
  if (!isPlainObject(rawReport)) {
    return null;
  }
  const findings = isPlainObject(rawReport.computational_findings)
    ? {
        ...(rawReport.computational_findings.image_quality
          ? { image_quality: sanitizeBoundedPlainData(rawReport.computational_findings.image_quality) }
          : {}),
        ...(rawReport.computational_findings.image_preprocessing
          ? {
              image_preprocessing: sanitizeBoundedPlainData(
                rawReport.computational_findings.image_preprocessing,
              ),
            }
          : {}),
        ...(rawReport.computational_findings.visual_features
          ? {
              visual_features: sanitizeBoundedPlainData(
                rawReport.computational_findings.visual_features,
              ),
            }
          : {}),
      }
    : {};

  return {
    report_version: typeof rawReport.report_version === 'string' ? rawReport.report_version : '1.0.0',
    generated_deterministically: Boolean(rawReport.generated_deterministically ?? true),
    educational_summary:
      typeof rawReport.educational_summary === 'string' ? rawReport.educational_summary : '',
    image_quality_status: rawReport.image_quality_status ?? null,
    preprocessing_performed: Boolean(rawReport.preprocessing_performed),
    feature_analysis_status: rawReport.feature_analysis_status ?? null,
    computational_findings: findings,
    historical_comparison: sanitizeHistoryPayload(rawReport.historical_comparison),
    reference_comparison: sanitizeComparisonPayload(rawReport.reference_comparison),
    unavailable_or_failed_items: Array.isArray(rawReport.unavailable_or_failed_items)
      ? rawReport.unavailable_or_failed_items
      : [],
    limitations: Array.isArray(rawReport.limitations) ? rawReport.limitations : [],
    recommended_next_step:
      typeof rawReport.recommended_next_step === 'string' ? rawReport.recommended_next_step : '',
    disclaimer:
      typeof rawReport.disclaimer === 'string' && rawReport.disclaimer.trim()
        ? rawReport.disclaimer
        : DEFAULT_EDUCATIONAL_DISCLAIMER,
  };
}

function serializeAgentAnalysis(result, { lesionId, previousRecordId, currentRecordId }) {
  return {
    lesionId,
    previousRecordId,
    currentRecordId,
    userConfirmedSameLesion: true,
    analyzedAt: new Date().toISOString(),
    requestId: result.request_id ?? null,
    completionStatus: result.completion_status,
    agentSummary: typeof result.agent_summary === 'string' ? result.agent_summary : '',
    promptVersion: typeof result.prompt_version === 'string' ? result.prompt_version : null,
    toolsSelected: Array.isArray(result.tools_selected) ? result.tools_selected : [],
    toolsExecuted: Array.isArray(result.tools_executed) ? result.tools_executed : [],
    toolExecutionHistory: Array.isArray(result.tool_execution_history)
      ? result.tool_execution_history.map((entry) => ({
          tool_name: entry.tool_name,
          status: entry.status,
          duration_ms: entry.duration_ms,
          error_code: entry.error_code ?? null,
          message: entry.message ?? null,
        }))
      : [],
    imageQuality: result.image_quality ? sanitizeBoundedPlainData(result.image_quality) : null,
    imagePreprocessing: result.image_preprocessing
      ? sanitizeBoundedPlainData(result.image_preprocessing)
      : null,
    visualFeatures: result.visual_features ? sanitizeBoundedPlainData(result.visual_features) : null,
    historicalRecords: sanitizeHistoryPayload(result.historical_records),
    lesionComparison: sanitizeComparisonPayload(result.lesion_comparison),
    safetyValidation: sanitizeSafetyPayload(result.safety_validation),
    finalReport: sanitizeFinalReportPayload(result.final_report),
    missingInformation: Array.isArray(result.missing_information)
      ? result.missing_information
      : [],
    warnings: Array.isArray(result.warnings) ? result.warnings : [],
    iterations: typeof result.iterations === 'number' ? result.iterations : 0,
    disclaimer:
      typeof result.disclaimer === 'string' && result.disclaimer.trim()
        ? result.disclaimer
        : DEFAULT_EDUCATIONAL_DISCLAIMER,
  };
}

function generateId(prefix) {
  return `${prefix}_${crypto.randomBytes(8).toString('hex')}`;
}

function serializeImageMetadata(imageReference, { lesionId, recordId, imageAvailable = true }) {
  if (!imageReference) {
    return null;
  }
  return {
    sha256: imageReference.sha256,
    mimeType: imageReference.mimeType,
    fileSizeBytes: imageReference.fileSizeBytes,
    width: imageReference.width ?? null,
    height: imageReference.height ?? null,
    originalFilename: imageReference.originalFilename || 'upload',
    imageAvailable,
    imageUrl: recordId
      ? `/api/lesions/${encodeURIComponent(lesionId)}/records/${encodeURIComponent(recordId)}/image`
      : null,
  };
}

function serializeRecord(doc, { imageAvailable = true } = {}) {
  return {
    recordId: doc.recordId,
    lesionId: doc.lesionId,
    uploadTimestamp: doc.uploadTimestamp,
    notes: doc.notes || '',
    isOriginal: Boolean(doc.isOriginal),
    imageValidationStatus: doc.imageValidationStatus || 'validated',
    image: serializeImageMetadata(doc.imageReference, {
      lesionId: doc.lesionId,
      recordId: doc.recordId,
      imageAvailable,
    }),
    imageQuality: doc.imageQuality ?? null,
    analysisResults: doc.analysisResults ?? null,
    mlPredictions: savedPredictions(doc),
    createdAt: doc.createdAt,
    updatedAt: doc.updatedAt,
  };
}

function serializeComparison(doc) {
  const artifactUrls = {};
  const keys = doc.artifactKeys || {};
  for (const name of Object.keys(ARTIFACT_FIELD_MAP)) {
    if (keys[name]) {
      artifactUrls[name] = `/api/lesions/${encodeURIComponent(doc.lesionId)}/comparisons/${encodeURIComponent(doc.comparisonId)}/artifacts/${name}`;
    } else {
      artifactUrls[name] = null;
    }
  }

  return {
    comparisonId: doc.comparisonId,
    lesionId: doc.lesionId,
    previousRecordId: doc.previousRecordId,
    currentRecordId: doc.currentRecordId,
    comparisonTimestamp: doc.comparisonTimestamp,
    userConfirmedSameLesion: Boolean(doc.userConfirmedSameLesion),
    confirmedAt: doc.confirmedAt,
    reliability: doc.reliability,
    reliabilityReasons: Array.isArray(doc.reliabilityReasons) ? doc.reliabilityReasons : [],
    previousImageQuality: doc.previousImageQuality ?? null,
    currentImageQuality: doc.currentImageQuality ?? null,
    alignment: doc.alignment ?? null,
    detectedDifferences: doc.detectedDifferences ?? null,
    unavailableMeasurements: Array.isArray(doc.unavailableMeasurements)
      ? doc.unavailableMeasurements
      : [],
    warnings: Array.isArray(doc.warnings) ? doc.warnings : [],
    limitations: Array.isArray(doc.limitations) ? doc.limitations : [],
    disclaimer: doc.disclaimer,
    artifacts: artifactUrls,
    createdAt: doc.createdAt,
    updatedAt: doc.updatedAt,
  };
}

function serializeLesionSummary(doc) {
  return {
    lesionId: doc.lesionId,
    name: doc.name,
    description: doc.description || '',
    uploadTimestamp: doc.uploadTimestamp,
    latestUploadTimestamp: doc.latestUploadTimestamp || doc.uploadTimestamp,
    recordCount: typeof doc.recordCount === 'number' ? doc.recordCount : 0,
    hasOriginalImage: Boolean(doc.originalImageReference?.storageKey),
    imageQuality: doc.imageQuality ?? null,
    analysisResults: doc.analysisResults ?? null,
    comparisonCount: Array.isArray(doc.comparisonHistory) ? doc.comparisonHistory.length : 0,
    comparisonHistory: Array.isArray(doc.comparisonHistory)
      ? doc.comparisonHistory.map((entry) => ({
          comparisonId: entry.comparisonId,
          previousRecordId: entry.previousRecordId,
          currentRecordId: entry.currentRecordId,
          reliability: entry.reliability,
          comparisonTimestamp: entry.comparisonTimestamp,
        }))
      : [],
    createdAt: doc.createdAt,
    updatedAt: doc.updatedAt,
  };
}

function assertAuthenticatedUserId(userId) {
  if (!userId || typeof userId !== 'string' || userId.trim().length === 0) {
    throw new ApiError({
      statusCode: HTTP_STATUS.UNAUTHORIZED,
      code: 'UNAUTHORIZED',
      message: 'Authentication required. Please sign in to continue.',
    });
  }
  return userId.trim();
}

/**
 * Strictly validate Python comparison service response before persisting artifacts or DB documents.
 */
function validateComparisonResponseContract(
  result,
  { comparisonId, lesionId, previousRecordId, currentRecordId },
) {
  const fail = (message) =>
    new ApiError({
      statusCode: HTTP_STATUS.SERVICE_UNAVAILABLE,
      code: 'INVALID_COMPARISON_RESPONSE',
      message,
    });

  if (!result || typeof result !== 'object' || Array.isArray(result)) {
    throw fail('Comparison service returned an empty or malformed response.');
  }

  if (result.comparison_id !== comparisonId) {
    throw fail('Comparison response identifier did not match the authorized request.');
  }
  if (result.lesion_id !== lesionId) {
    throw fail('Comparison response lesion identifier did not match the authorized request.');
  }
  if (
    result.previous_record_id !== previousRecordId ||
    result.current_record_id !== currentRecordId
  ) {
    throw fail('Comparison response record identifiers did not match the authorized request.');
  }
  if (result.user_confirmed_same_lesion !== true) {
    throw fail('Comparison response lacked verified same-lesion confirmation.');
  }
  if (!VALID_RELIABILITY_VALUES.has(result.reliability)) {
    throw fail('Comparison response contained an invalid reliability classification.');
  }
  if (
    !result.alignment ||
    typeof result.alignment !== 'object' ||
    !VALID_ALIGNMENT_STATUSES.has(result.alignment.status)
  ) {
    throw fail('Comparison response contained malformed alignment details.');
  }
  if (!result.detected_differences || typeof result.detected_differences !== 'object') {
    throw fail('Comparison response contained malformed difference details.');
  }

  const decodedArtifacts = {};
  if (result.artifacts !== null && result.artifacts !== undefined) {
    if (typeof result.artifacts !== 'object' || Array.isArray(result.artifacts)) {
      throw fail('Comparison response artifacts payload is malformed.');
    }
    const allowedB64Fields = new Set(Object.values(ARTIFACT_FIELD_MAP));
    for (const key of Object.keys(result.artifacts)) {
      if (key === 'label' || key === 'invalid_overlap_masked') {
        continue;
      }
      if (!allowedB64Fields.has(key)) {
        throw fail(`Comparison response contained unexpected artifact field "${key}".`);
      }
    }
    for (const [artifactName, b64Field] of Object.entries(ARTIFACT_FIELD_MAP)) {
      const b64 = result.artifacts[b64Field];
      if (b64 === null || b64 === undefined || b64 === '') {
        continue;
      }
      if (typeof b64 !== 'string' || !/^[A-Za-z0-9+/=]+$/.test(b64)) {
        throw fail(`Comparison artifact "${artifactName}" is not valid base64.`);
      }
      const pngBuffer = Buffer.from(b64, 'base64');
      if (pngBuffer.length === 0 || pngBuffer.length > MAX_ARTIFACT_BYTES) {
        throw fail(`Comparison artifact "${artifactName}" has an invalid size.`);
      }
      if (pngBuffer.length < PNG_MAGIC.length || !pngBuffer.subarray(0, PNG_MAGIC.length).equals(PNG_MAGIC)) {
        throw fail(`Comparison artifact "${artifactName}" is not a valid PNG image.`);
      }
      decodedArtifacts[artifactName] = pngBuffer;
    }
  }

  return decodedArtifacts;
}

export function createLesionService(env, deps = {}) {
  const LesionModel = deps.LesionModel ?? Lesion;
  const LesionRecordModel = deps.LesionRecordModel ?? LesionRecord;
  const LesionComparisonModel = deps.LesionComparisonModel ?? LesionComparison;
  const logger = deps.logger;
  const storageService =
    deps.storageService ??
    createImageStorageService({
      baseDir: env.storageLocalDir,
      maxUploadBytes: env.maxUploadBytes,
    });
  const agentClient =
    deps.agentClient ??
    createAgentClient({
      baseUrl: env.agentServiceUrl,
      internalServiceToken: env.internalServiceToken,
      timeoutMs: env.agentServiceTimeoutMs,
      analysisTimeoutMs: env.agentAnalysisTimeoutMs,
      maxUploadBytes: env.maxUploadBytes,
      logger,
    });

  async function cleanupWrittenFiles(writtenKeys, context = {}) {
    for (const key of writtenKeys) {
      try {
        await storageService.deleteIfExists(key);
      } catch (cleanupError) {
        logger?.error?.('Compensating storage cleanup failed; orphaned file may exist', {
          ...context,
          storageKey: key,
          error: cleanupError,
        });
      }
    }
  }

  async function compensateDeleteDoc(Model, filter, context = {}) {
    if (typeof Model?.deleteOne !== 'function') {
      return;
    }
    try {
      await Model.deleteOne(filter);
    } catch (cleanupError) {
      logger?.error?.('Compensating database rollback failed; reconciliation required', {
        ...context,
        error: cleanupError,
      });
    }
  }

  async function findOwnedLesion(userId, lesionId) {
    const lesion = await LesionModel.findOne({ userId, lesionId });
    if (!lesion) {
      throw new ApiError({
        statusCode: HTTP_STATUS.NOT_FOUND,
        code: 'LESION_NOT_FOUND',
        message: 'Lesion record was not found.',
      });
    }
    return lesion;
  }

  async function loadAuthorizedRecordPair({
    ownerId,
    lesionId,
    previousRecordId,
    currentRecordId,
    confirmSameLesion,
    actionLabel = 'comparing',
  }) {
    // Independent server-side safety gate: explicit confirmation required every time.
    if (confirmSameLesion !== true) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'SAME_LESION_CONFIRMATION_REQUIRED',
        message: `You must explicitly confirm that both records represent the same physical lesion before ${actionLabel}.`,
      });
    }

    if (previousRecordId === currentRecordId) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'DUPLICATE_RECORD_SELECTION',
        message: 'Longitudinal analysis requires two distinct historical image records.',
      });
    }

    const lesionDoc = await findOwnedLesion(ownerId, lesionId);

    const [previousRecord, currentRecord] = await Promise.all([
      LesionRecordModel.findOne({ userId: ownerId, lesionId, recordId: previousRecordId }).lean(),
      LesionRecordModel.findOne({ userId: ownerId, lesionId, recordId: currentRecordId }).lean(),
    ]);

    if (!previousRecord || !currentRecord) {
      throw new ApiError({
        statusCode: HTTP_STATUS.NOT_FOUND,
        code: 'RECORD_NOT_FOUND',
        message:
          'Both selected image records must exist, belong to your account, and belong to this lesion.',
      });
    }

    // Enforce chronological ordering (M8): reject reversed timestamps; allow equal timestamps.
    const prevTime = previousRecord.uploadTimestamp
      ? new Date(previousRecord.uploadTimestamp).getTime()
      : null;
    const currTime = currentRecord.uploadTimestamp
      ? new Date(currentRecord.uploadTimestamp).getTime()
      : null;
    if (
      prevTime !== null &&
      currTime !== null &&
      Number.isFinite(prevTime) &&
      Number.isFinite(currTime) &&
      prevTime > currTime
    ) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'INVALID_RECORD_ORDER',
        message:
          'The previous record must not have a later upload timestamp than the current record.',
      });
    }

    // Read original image bytes strictly from authorized local storage (never modified).
    const [previousBuffer, currentBuffer] = await Promise.all([
      storageService.readImageBuffer(previousRecord.imageReference?.storageKey),
      storageService.readImageBuffer(currentRecord.imageReference?.storageKey),
    ]);

    // Verify SHA-256 integrity before forwarding bytes to Python (M4).
    if (!verifyBufferDigest(previousBuffer, previousRecord.imageReference?.sha256)) {
      throw new ApiError({
        statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
        code: 'IMAGE_INTEGRITY_FAILED',
        message: 'Stored previous image failed integrity verification and cannot be processed.',
      });
    }
    if (!verifyBufferDigest(currentBuffer, currentRecord.imageReference?.sha256)) {
      throw new ApiError({
        statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
        code: 'IMAGE_INTEGRITY_FAILED',
        message: 'Stored current image failed integrity verification and cannot be processed.',
      });
    }

    return { lesionDoc, previousRecord, currentRecord, previousBuffer, currentBuffer };
  }

  return {
    async createLesion({ userId, name, description = '', notes = '', imageFile = null }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const lesionId = generateId('les');
      const now = new Date();

      let originalImageReference = null;
      let initialRecord = null;
      let imageQuality = null;
      let analysisResults = null;
      let imageValidationStatus = 'validated';
      const warnings = [];
      const writtenKeys = [];

      let recordId = null;
      if (imageFile) {
        // 1. Local magic-byte / size / extension / MIME check before any remote call or disk write.
        const preValidated = validateUploadedImageFile(imageFile, {
          maxBytes: env.maxUploadBytes,
        });

        // 2. Validate & decode via Phase 3 Python pipeline BEFORE persisting bytes to disk/DB (H6).
        //    Deterministic validation errors (400/413/415) throw immediately with zero side effects.
        const assessment = await agentClient.assessUploadedImage({
          buffer: imageFile.buffer,
          filename: preValidated.originalFilename,
          mimeType: preValidated.mimeType,
        });
        imageQuality = assessment.imageQuality;
        analysisResults = assessment.analysisResults;
        imageValidationStatus = assessment.imageValidationStatus || 'validated';
        warnings.push(...assessment.warnings);

        recordId = generateId('rec');
        originalImageReference = await storageService.saveOriginalImage({
          userId: ownerId,
          lesionId,
          recordId,
          file: imageFile,
        });
        writtenKeys.push(originalImageReference.storageKey);

        if (imageQuality?.validation?.width && imageQuality?.validation?.height) {
          originalImageReference.width = imageQuality.validation.width;
          originalImageReference.height = imageQuality.validation.height;
        }
      }

      let lesionDoc = null;
      try {
        lesionDoc = await LesionModel.create({
          userId: ownerId,
          lesionId,
          name: name.trim(),
          description: String(description || '').trim(),
          originalImageReference,
          uploadTimestamp: now,
          latestUploadTimestamp: now,
          recordCount: imageFile ? 1 : 0,
          analysisResults,
          imageQuality,
          comparisonHistory: [],
        });

        if (imageFile && originalImageReference && recordId) {
          initialRecord = await LesionRecordModel.create({
            userId: ownerId,
            lesionId,
            lesionRef: lesionDoc._id,
            recordId,
            imageReference: originalImageReference,
            uploadTimestamp: now,
            notes: String(notes || '').trim(),
            analysisResults,
            imageQuality,
            isOriginal: true,
            imageValidationStatus,
          });
        }
      } catch (dbError) {
        if (lesionDoc?._id) {
          await compensateDeleteDoc(LesionModel, { _id: lesionDoc._id, userId: ownerId }, {
            operation: 'createLesion',
            lesionId,
          });
        }
        if (writtenKeys.length > 0) {
          await cleanupWrittenFiles(writtenKeys, { operation: 'createLesion', lesionId });
        }
        throw dbError;
      }

      return {
        lesion: serializeLesionSummary(lesionDoc),
        initialRecord: initialRecord ? serializeRecord(initialRecord, { imageAvailable: true }) : null,
        warnings,
        imageValidationStatus: imageFile ? imageValidationStatus : null,
      };
    },

    async addImageRecord({ userId, lesionId, notes = '', imageFile }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const existingLesion = await findOwnedLesion(ownerId, lesionId);

      if (!imageFile) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'IMAGE_REQUIRED',
          message: 'An image file upload is required.',
        });
      }

      // 1. Validate format/size locally, then run Phase 3 decode/validation BEFORE storage write (H6).
      const preValidated = validateUploadedImageFile(imageFile, {
        maxBytes: env.maxUploadBytes,
      });
      const assessment = await agentClient.assessUploadedImage({
        buffer: imageFile.buffer,
        filename: preValidated.originalFilename,
        mimeType: preValidated.mimeType,
      });
      const imageValidationStatus = assessment.imageValidationStatus || 'validated';

      const recordId = generateId('rec');
      const now = new Date();
      const imageReference = await storageService.saveOriginalImage({
        userId: ownerId,
        lesionId: existingLesion.lesionId,
        recordId,
        file: imageFile,
      });
      const writtenKeys = [imageReference.storageKey];

      if (assessment.imageQuality?.validation?.width && assessment.imageQuality?.validation?.height) {
        imageReference.width = assessment.imageQuality.validation.width;
        imageReference.height = assessment.imageQuality.validation.height;
      }

      // 2. Atomically elect at most ONE original record when lesion was metadata-only (H2).
      let claimedOriginal = false;
      let previousUploadTimestamp;
      try {
        const elected = await LesionModel.findOneAndUpdate(
          {
            userId: ownerId,
            lesionId: existingLesion.lesionId,
            originalImageReference: null,
          },
          {
            $set: {
              originalImageReference: imageReference,
              uploadTimestamp: now,
            },
          },
          { returnDocument: 'before' },
        );
        claimedOriginal = Boolean(elected);
        if (elected) {
          previousUploadTimestamp = elected.uploadTimestamp;
        }
      } catch (electionError) {
        await cleanupWrittenFiles(writtenKeys, { operation: 'addImageRecord:electOriginal', lesionId });
        throw electionError;
      }

      let recordDoc = null;
      let updatedLesion = null;
      try {
        recordDoc = await LesionRecordModel.create({
          userId: ownerId,
          lesionId: existingLesion.lesionId,
          lesionRef: existingLesion._id,
          recordId,
          imageReference,
          uploadTimestamp: now,
          notes: String(notes || '').trim(),
          analysisResults: assessment.analysisResults,
          imageQuality: assessment.imageQuality,
          isOriginal: claimedOriginal,
          imageValidationStatus,
        });

        // 3. Atomic counter and timestamp update — never overwrites concurrent updates (H2).
        const updateDoc = {
          $inc: { recordCount: 1 },
          $max: { latestUploadTimestamp: now },
        };
        const setFields = {};
        if (assessment.imageQuality !== null && assessment.imageQuality !== undefined) {
          setFields.imageQuality = assessment.imageQuality;
        }
        if (assessment.analysisResults !== null && assessment.analysisResults !== undefined) {
          setFields.analysisResults = assessment.analysisResults;
        }
        if (Object.keys(setFields).length > 0) {
          updateDoc.$set = setFields;
        }

        updatedLesion = await LesionModel.findOneAndUpdate(
          { userId: ownerId, lesionId: existingLesion.lesionId },
          updateDoc,
          { returnDocument: 'after' },
        );
        if (!updatedLesion) {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'LESION_NOT_FOUND',
            message: 'Parent lesion record could not be updated.',
          });
        }
      } catch (dbError) {
        if (recordDoc?._id) {
          await compensateDeleteDoc(LesionRecordModel, { _id: recordDoc._id, userId: ownerId }, {
            operation: 'addImageRecord',
            lesionId,
            recordId,
          });
        }
        if (claimedOriginal) {
          try {
            const revertFields = { originalImageReference: null };
            if (previousUploadTimestamp !== undefined) {
              revertFields.uploadTimestamp = previousUploadTimestamp;
            }
            await LesionModel.findOneAndUpdate(
              {
                userId: ownerId,
                lesionId: existingLesion.lesionId,
                'originalImageReference.storageKey': imageReference.storageKey,
              },
              { $set: revertFields },
            );
          } catch (revertError) {
            logger?.error?.('Failed to revert claimed originalImageReference', {
              operation: 'addImageRecord',
              lesionId,
              recordId,
              error: revertError,
            });
          }
        }
        await cleanupWrittenFiles(writtenKeys, { operation: 'addImageRecord', lesionId, recordId });
        throw dbError;
      }

      return {
        lesion: serializeLesionSummary(updatedLesion),
        record: serializeRecord(recordDoc, { imageAvailable: true }),
        warnings: assessment.warnings,
        imageValidationStatus,
      };
    },

    async listLesions({ userId }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const lesions = await LesionModel.find({ userId: ownerId })
        .sort({ latestUploadTimestamp: -1 })
        .lean();

      return lesions.map((doc) => serializeLesionSummary(doc));
    },

    async getLesionDetails({ userId, lesionId }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const lesionDoc = await findOwnedLesion(ownerId, lesionId);

      const records = await LesionRecordModel.find({
        userId: ownerId,
        lesionId: lesionDoc.lesionId,
      })
        .sort({ uploadTimestamp: 1 })
        .lean();

      const comparisons = await LesionComparisonModel.find({
        userId: ownerId,
        lesionId: lesionDoc.lesionId,
      })
        .sort({ comparisonTimestamp: -1 })
        .lean();

      const serializedRecords = await Promise.all(
        records.map(async (rec) => {
          const available = await storageService.exists(rec.imageReference?.storageKey);
          return serializeRecord(rec, { imageAvailable: available });
        }),
      );

      return {
        lesion: serializeLesionSummary(lesionDoc),
        records: serializedRecords,
        comparisons: comparisons.map((cmp) => serializeComparison(cmp)),
      };
    },

    async getLesionRecords({ userId, lesionId }) {
      const ownerId = assertAuthenticatedUserId(userId);
      await findOwnedLesion(ownerId, lesionId);

      const records = await LesionRecordModel.find({ userId: ownerId, lesionId })
        .sort({ uploadTimestamp: 1 })
        .lean();

      return Promise.all(
        records.map(async (rec) => {
          const available = await storageService.exists(rec.imageReference?.storageKey);
          return serializeRecord(rec, { imageAvailable: available });
        }),
      );
    },

    async modelStatus({ userId }) {
      return modelStatus(agentClient, assertAuthenticatedUserId(userId));
    },

    async predictRecord({ userId, lesionId, recordId }) {
      const filter = { userId: assertAuthenticatedUserId(userId), lesionId, recordId };
      await findOwnedLesion(filter.userId, lesionId);
      const { buffer, mimeType } = await this.getRecordImage(filter);
      const sha = crypto.createHash('sha256').update(buffer).digest('hex');
      return predictRecord({ Model: LesionRecordModel, agent: agentClient, filter, buffer, mimeType, sha });
    },

    async getRecordImage({ userId, lesionId, recordId }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const record = await LesionRecordModel.findOne({
        userId: ownerId,
        lesionId,
        recordId,
      }).lean();
      if (!record) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'RECORD_NOT_FOUND',
          message: 'Lesion image record was not found.',
        });
      }
      const buffer = await storageService.readImageBuffer(record.imageReference?.storageKey);
      if (!verifyBufferDigest(buffer, record.imageReference?.sha256)) {
        throw new ApiError({
          statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
          code: 'IMAGE_INTEGRITY_FAILED',
          message: 'Stored image failed integrity verification and cannot be served.',
        });
      }
      return {
        buffer,
        mimeType: record.imageReference?.mimeType || 'application/octet-stream',
      };
    },

    async requestComparison({
      userId,
      lesionId,
      previousRecordId,
      currentRecordId,
      confirmSameLesion,
    }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const { lesionDoc, previousRecord, currentRecord, previousBuffer, currentBuffer } =
        await loadAuthorizedRecordPair({
          ownerId,
          lesionId,
          previousRecordId,
          currentRecordId,
          confirmSameLesion,
          actionLabel: 'comparing',
        });

      const comparisonId = generateId('cmp');
      const confirmedAt = new Date();

      const result = await agentClient.compareLesionImages({
        userId: ownerId,
        lesionId,
        comparisonId,
        previousRecord,
        previousBuffer,
        currentRecord,
        currentBuffer,
        userConfirmedSameLesion: true,
      });

      // Validate Python response contract BEFORE writing any artifacts or DB records (M5).
      const decodedArtifacts = validateComparisonResponseContract(result, {
        comparisonId,
        lesionId,
        previousRecordId,
        currentRecordId,
      });

      // Persist comparison visualization PNGs with compensating cleanup tracking (H1).
      const artifactKeys = {
        previous: null,
        current: null,
        aligned: null,
        overlay: null,
        difference: null,
        composite: null,
      };
      const writtenKeys = [];
      let comparisonDoc = null;

      try {
        for (const [artifactName, pngBuffer] of Object.entries(decodedArtifacts)) {
          const savedKey = await storageService.saveComparisonArtifact({
            userId: ownerId,
            lesionId,
            comparisonId,
            artifactName,
            pngBuffer,
          });
          if (savedKey) {
            artifactKeys[artifactName] = savedKey;
            writtenKeys.push(savedKey);
          }
        }

        const comparisonTimestamp = result.comparison_timestamp
          ? new Date(result.comparison_timestamp)
          : new Date();

        comparisonDoc = await LesionComparisonModel.create({
          userId: ownerId,
          lesionId,
          lesionRef: lesionDoc._id,
          comparisonId,
          previousRecordId,
          currentRecordId,
          comparisonTimestamp,
          userConfirmedSameLesion: true,
          confirmedAt,
          reliability: result.reliability,
          reliabilityReasons: Array.isArray(result.reliability_reasons)
            ? result.reliability_reasons
            : [],
          previousImageQuality: result.previous_image_quality ?? null,
          currentImageQuality: result.current_image_quality ?? null,
          alignment: result.alignment ?? null,
          detectedDifferences: result.detected_differences ?? null,
          unavailableMeasurements: Array.isArray(result.unavailable_measurements)
            ? result.unavailable_measurements
            : [],
          warnings: Array.isArray(result.warnings) ? result.warnings : [],
          limitations: Array.isArray(result.limitations) ? result.limitations : [],
          disclaimer:
            result.disclaimer ||
            'Educational photographic comparison only — NOT a medical diagnosis or biological change confirmation.',
          artifactKeys,
        });

        // Atomic $push prevents lost updates or Mongoose VersionError under concurrency (H2).
        const updatedLesion = await LesionModel.findOneAndUpdate(
          { userId: ownerId, lesionId },
          {
            $push: {
              comparisonHistory: {
                comparisonId,
                comparisonRef: comparisonDoc._id,
                previousRecordId,
                currentRecordId,
                reliability: comparisonDoc.reliability,
                comparisonTimestamp,
              },
            },
          },
          { returnDocument: 'after' },
        );
        if (!updatedLesion) {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'LESION_NOT_FOUND',
            message: 'Parent lesion record could not be updated with comparison history.',
          });
        }
      } catch (dbError) {
        if (comparisonDoc?._id) {
          await compensateDeleteDoc(
            LesionComparisonModel,
            { _id: comparisonDoc._id, userId: ownerId },
            { operation: 'requestComparison', lesionId, comparisonId },
          );
        }
        if (writtenKeys.length > 0) {
          await cleanupWrittenFiles(writtenKeys, {
            operation: 'requestComparison',
            lesionId,
            comparisonId,
          });
        }
        throw dbError;
      }

      return serializeComparison(comparisonDoc);
    },

    async getComparison({ userId, lesionId, comparisonId }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const doc = await LesionComparisonModel.findOne({
        userId: ownerId,
        lesionId,
        comparisonId,
      }).lean();
      if (!doc) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'COMPARISON_NOT_FOUND',
          message: 'Comparison result was not found.',
        });
      }
      return serializeComparison(doc);
    },

    async getComparisonArtifact({ userId, lesionId, comparisonId, artifactName }) {
      const ownerId = assertAuthenticatedUserId(userId);
      if (!Object.hasOwn(ARTIFACT_FIELD_MAP, artifactName)) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'INVALID_ARTIFACT_NAME',
          message: 'Requested comparison artifact name is invalid.',
        });
      }
      const doc = await LesionComparisonModel.findOne({
        userId: ownerId,
        lesionId,
        comparisonId,
      }).lean();
      if (!doc) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'COMPARISON_NOT_FOUND',
          message: 'Comparison result was not found.',
        });
      }
      const storageKey = doc.artifactKeys?.[artifactName];
      if (!storageKey) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'ARTIFACT_NOT_AVAILABLE',
          message: `The "${artifactName}" visualization is not available for this comparison.`,
        });
      }
      const buffer = await storageService.readImageBuffer(storageKey);
      return { buffer, mimeType: 'image/png' };
    },

    async analyzeLesionRecord({
      userId,
      lesionId,
      currentRecordId,
      previousRecordId,
      confirmSameLesion,
    }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const { lesionDoc, previousRecord, currentRecord, previousBuffer, currentBuffer } =
        await loadAuthorizedRecordPair({
          ownerId,
          lesionId,
          previousRecordId,
          currentRecordId,
          confirmSameLesion,
          actionLabel: 'analyzing',
        });

      const allRecords = await LesionRecordModel.find({
        userId: ownerId,
        lesionId: lesionDoc.lesionId,
      })
        .sort({ uploadTimestamp: -1 })
        .lean();

      const historyRecords = await buildAuthorizedHistoryRecords({
        allRecords,
        previousRecordId: previousRecord.recordId,
        currentRecordId: currentRecord.recordId,
        storageService,
      });

      const result = await agentClient.analyzeWithAgent({
        userId: ownerId,
        fileBuffer: currentBuffer,
        filename: currentRecord.imageReference?.originalFilename || 'current.png',
        mimeType: currentRecord.imageReference?.mimeType || 'image/png',
        analysisRequest: DEFAULT_AGENT_ANALYSIS_REQUEST,
        context: {
          lesion_id: lesionDoc.lesionId,
          previous_record_id: previousRecord.recordId,
          current_record_id: currentRecord.recordId,
          previous_lesion_id: previousRecord.lesionId,
          current_lesion_id: currentRecord.lesionId,
          user_confirmed_same_lesion: true,
          compare_with_history: true,
        },
        previousFile: {
          buffer: previousBuffer,
          filename: previousRecord.imageReference?.originalFilename || 'previous.png',
          mimeType: previousRecord.imageReference?.mimeType || 'image/png',
        },
        historyRecords,
      });

      validateAgentAnalyzeResponseContract(result, {
        lesionId: lesionDoc.lesionId,
        previousRecordId: previousRecord.recordId,
        currentRecordId: currentRecord.recordId,
      });

      return serializeAgentAnalysis(result, {
        lesionId: lesionDoc.lesionId,
        previousRecordId: previousRecord.recordId,
        currentRecordId: currentRecord.recordId,
      });
    },

    async generateReportPdf({
      userId,
      lesionId,
      currentRecordId,
      previousRecordId = null,
      comparisonId = null,
      educationalExplanation = '',
      recommendedNextStep = null,
      completionStatus = null,
      analysisTimestamp = null,
      warnings = [],
      limitations = [],
      missingInformation = [],
    }) {
      const ownerId = assertAuthenticatedUserId(userId);
      const lesionDoc = await LesionModel.findOne({ userId: ownerId, lesionId }).lean();
      if (!lesionDoc) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'LESION_NOT_FOUND',
          message: 'Lesion record was not found.',
        });
      }

      const currentRecord = await LesionRecordModel.findOne({
        userId: ownerId,
        lesionId: lesionDoc.lesionId,
        recordId: currentRecordId,
      }).lean();
      if (!currentRecord) {
        throw new ApiError({
          statusCode: HTTP_STATUS.NOT_FOUND,
          code: 'RECORD_NOT_FOUND',
          message: 'Requested lesion image record was not found.',
        });
      }

      let previousRecord = null;
      if (previousRecordId) {
        if (previousRecordId === currentRecord.recordId) {
          throw new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'DUPLICATE_RECORD_SELECTION',
            message: 'Previous and current record identifiers must be distinct.',
          });
        }
        previousRecord = await LesionRecordModel.findOne({
          userId: ownerId,
          lesionId: lesionDoc.lesionId,
          recordId: previousRecordId,
        }).lean();
        if (!previousRecord) {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'RECORD_NOT_FOUND',
            message: 'Referenced previous lesion image record was not found.',
          });
        }
      }

      let comparisonDoc = null;
      if (comparisonId) {
        const cmpQuery = {
          userId: ownerId,
          lesionId: lesionDoc.lesionId,
          comparisonId,
          currentRecordId: currentRecord.recordId,
        };
        if (previousRecord) {
          cmpQuery.previousRecordId = previousRecord.recordId;
        }
        comparisonDoc = await LesionComparisonModel.findOne(cmpQuery).lean();
        if (!comparisonDoc) {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'COMPARISON_NOT_FOUND',
            message: 'Referenced comparison record was not found for this lesion record pair.',
          });
        }
      } else {
        const cmpQuery = {
          userId: ownerId,
          lesionId: lesionDoc.lesionId,
          currentRecordId: currentRecord.recordId,
        };
        if (previousRecord) {
          cmpQuery.previousRecordId = previousRecord.recordId;
        }
        comparisonDoc = await LesionComparisonModel.findOne(cmpQuery)
          .sort({ comparisonTimestamp: -1 })
          .lean();
      }

      const safeUserRef = `user_${String(ownerId).slice(-8)}`;
      const mergedWarnings = Array.from(
        new Set([
          ...(Array.isArray(warnings) ? warnings : []),
          ...(Array.isArray(comparisonDoc?.warnings) ? comparisonDoc.warnings : []),
        ]),
      ).slice(0, 50);
      const mergedLimitations = Array.from(
        new Set([
          ...(Array.isArray(limitations) ? limitations : []),
          ...(Array.isArray(comparisonDoc?.limitations) ? comparisonDoc.limitations : []),
        ]),
      ).slice(0, 50);

      const historicalComparison = comparisonDoc
        ? {
            status: 'available',
            reliability: comparisonDoc.reliability,
            comparison_id: comparisonDoc.comparisonId,
            previous_record_id: comparisonDoc.previousRecordId,
            current_record_id: comparisonDoc.currentRecordId,
            alignment: comparisonDoc.alignment ?? null,
            detected_differences: comparisonDoc.detectedDifferences ?? null,
            message:
              `Longitudinal photographic comparison completed with reliability '${comparisonDoc.reliability}'. ` +
              'Photographic differences do not confirm biological change.',
          }
        : null;

      if (!previousRecord && comparisonDoc?.previousRecordId) {
        previousRecord = await LesionRecordModel.findOne({ userId: ownerId, lesionId,
          recordId: comparisonDoc.previousRecordId }).lean();
      }
      const photo = async record => {
        if (!record?.imageReference?.storageKey) return null;
        const { buffer } = await this.getRecordImage({ userId: ownerId, lesionId, recordId: record.recordId });
        return buffer.toString('base64');
      };
      const prediction = record => record?.abstained ? null : pdfPrediction(record);
      const currentPrediction = prediction(currentRecord);
      const reportPayload = {
        notes: currentRecord.notes || '',
        previous_notes: previousRecord?.notes || '',
        photo_base64: await photo(currentRecord),
        previous_photo_base64: await photo(previousRecord),
        previous_image_sha256: previousRecord?.imageReference?.sha256 ?? null,
        attention_base64: currentPrediction ? savedPredictions(currentRecord).at(-1)?.heatmap ?? null : null,
        abstained: currentRecord.abstained === true,
        user_reference: safeUserRef,
        lesion_id: lesionDoc.lesionId,
        lesion_name: lesionDoc.name || 'Unnamed lesion',
        current_record_id: currentRecord.recordId,
        previous_record_id: previousRecord?.recordId ?? comparisonDoc?.previousRecordId ?? null,
        image_upload_date: currentRecord.uploadTimestamp
          ? new Date(currentRecord.uploadTimestamp).toISOString()
          : new Date().toISOString(),
        previous_image_upload_date: previousRecord?.uploadTimestamp
          ? new Date(previousRecord.uploadTimestamp).toISOString()
          : null,
        image_sha256: currentRecord.imageReference?.sha256 ?? null,
        analysis_timestamp: analysisTimestamp || new Date().toISOString(),
        completion_status: completionStatus || 'record_summary',
        image_quality: sanitizeBoundedPlainData(currentRecord.imageQuality ?? null),
        visual_features: sanitizeBoundedPlainData(currentRecord.analysisResults ?? null),
        ml_prediction: currentPrediction,
        historical_comparison: sanitizeBoundedPlainData(historicalComparison),
        educational_explanation:
          typeof educationalExplanation === 'string' && educationalExplanation.trim()
            ? educationalExplanation.trim()
            : 'Computational image metadata summary generated from stored verified record data. ' +
              'These observations are strictly educational and non-diagnostic.',
        recommended_next_step:
          typeof recommendedNextStep === 'string' && recommendedNextStep.trim()
            ? recommendedNextStep.trim()
            : 'If you have any concern about a changing, symptomatic, or unusual skin spot, ' +
              'schedule an evaluation with a qualified healthcare professional or dermatologist.',
        warnings: mergedWarnings,
        limitations: mergedLimitations,
        missing_information: Array.isArray(missingInformation) ? missingInformation.slice(0, 50) : [],
      };

      const { buffer } = await agentClient.generateReportPdf({
        userId: ownerId,
        reportPayload,
      });


      const filename = "DermaGuard-Skin-Assessment.pdf";
      return { buffer, filename };
    },
  };
}
