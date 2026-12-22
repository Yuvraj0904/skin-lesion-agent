import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';

const SAFE_SEGMENT_REGEX = /^[a-zA-Z0-9_-]{1,128}$/;
const SHA256_HEX_REGEX = /^[a-f0-9]{64}$/i;

export const SUPPORTED_IMAGE_FORMATS = Object.freeze({
  'image/jpeg': { ext: 'jpg', label: 'JPEG' },
  'image/png': { ext: 'png', label: 'PNG' },
  'image/webp': { ext: 'webp', label: 'WebP' },
});

const EXTENSION_TO_MIME = Object.freeze({
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
});

/**
 * Inspect image file magic bytes independently of client-supplied MIME or extension.
 *
 * @param {Buffer} buffer
 * @returns {'image/jpeg' | 'image/png' | 'image/webp' | null}
 */
export function detectImageMimeType(buffer) {
  if (!Buffer.isBuffer(buffer) || buffer.length < 12) {
    return null;
  }

  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    return 'image/png';
  }

  // JPEG: FF D8 FF
  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return 'image/jpeg';
  }

  // WebP: RIFF....WEBP
  if (
    buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buffer.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    return 'image/webp';
  }

  return null;
}

export function computeBufferSha256(buffer) {
  return crypto.createHash('sha256').update(buffer).digest('hex');
}

/**
 * Verify a buffer's SHA-256 digest against an expected hex digest using constant-time comparison.
 */
export function verifyBufferDigest(buffer, expectedSha256) {
  if (!Buffer.isBuffer(buffer) || typeof expectedSha256 !== 'string' || !SHA256_HEX_REGEX.test(expectedSha256)) {
    return false;
  }
  const actualBuf = Buffer.from(computeBufferSha256(buffer), 'hex');
  const expectedBuf = Buffer.from(expectedSha256.toLowerCase(), 'hex');
  if (actualBuf.length !== expectedBuf.length) {
    return false;
  }
  return crypto.timingSafeEqual(actualBuf, expectedBuf);
}

export function sanitizeFilename(rawName) {
  if (typeof rawName !== 'string' || rawName.trim().length === 0) {
    return 'upload';
  }
  const base = path.basename(rawName).replace(/[\x00-\x1f\x7f<>:"/\\|?*]/g, '_').trim();
  if (!base) {
    return 'upload';
  }
  return base.slice(0, 180);
}

function assertSafeSegment(value, label) {
  if (typeof value !== 'string' || !SAFE_SEGMENT_REGEX.test(value)) {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'INVALID_IDENTIFIER',
      message: `Invalid ${label} identifier.`,
    });
  }
}

export function validateUploadedImageFile(file, { maxBytes = 10 * 1024 * 1024 } = {}) {
  if (!file || !Buffer.isBuffer(file.buffer)) {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'IMAGE_REQUIRED',
      message: 'An image file upload is required.',
    });
  }

  if (file.buffer.length === 0) {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'EMPTY_FILE',
      message: 'Uploaded image file is empty.',
    });
  }

  if (file.buffer.length > maxBytes) {
    throw new ApiError({
      statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
      code: 'FILE_TOO_LARGE',
      message: `Uploaded image exceeds the maximum allowed size of ${Math.round(maxBytes / (1024 * 1024))} MB.`,
    });
  }

  const detectedMime = detectImageMimeType(file.buffer);
  if (!detectedMime || !SUPPORTED_IMAGE_FORMATS[detectedMime]) {
    throw new ApiError({
      statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
      code: 'UNSUPPORTED_IMAGE_FORMAT',
      message: 'Only valid JPEG, PNG, and WebP images are supported.',
    });
  }

  const safeFilename = sanitizeFilename(file.originalname);
  const ext = path.extname(safeFilename).toLowerCase();
  if (ext && EXTENSION_TO_MIME[ext] && EXTENSION_TO_MIME[ext] !== detectedMime) {
    throw new ApiError({
      statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
      code: 'IMAGE_FORMAT_MISMATCH',
      message: 'Uploaded file extension does not match its detected image format.',
    });
  }

  const declaredMime =
    typeof file.mimetype === 'string' ? file.mimetype.split(';', 1)[0].trim().toLowerCase() : '';
  const normalizedDeclared =
    declaredMime === 'image/jpg'
      ? 'image/jpeg'
      : declaredMime === 'image/x-png'
        ? 'image/png'
        : declaredMime;
  if (
    normalizedDeclared &&
    normalizedDeclared !== 'application/octet-stream' &&
    SUPPORTED_IMAGE_FORMATS[normalizedDeclared] &&
    normalizedDeclared !== detectedMime
  ) {
    throw new ApiError({
      statusCode: HTTP_STATUS.UNPROCESSABLE_ENTITY,
      code: 'IMAGE_FORMAT_MISMATCH',
      message: 'Uploaded Content-Type does not match the detected image format.',
    });
  }

  return {
    mimeType: detectedMime,
    ext: SUPPORTED_IMAGE_FORMATS[detectedMime].ext,
    originalFilename: safeFilename,
    sha256: computeBufferSha256(file.buffer),
    fileSizeBytes: file.buffer.length,
  };
}

function isWithinRoot(candidatePath, rootPath) {
  const rootWithSep = rootPath.endsWith(path.sep) ? rootPath : `${rootPath}${path.sep}`;
  return candidatePath.startsWith(rootWithSep);
}

/**
 * Create a local filesystem image storage service rooted strictly inside `baseDir`.
 *
 * Original uploaded images and comparison artifacts are written exclusively with
 * `flag: 'wx'` so existing files are never overwritten. Symlink escapes are rejected
 * via canonical `realpath()` verification against the storage root.
 */
export function createImageStorageService({ baseDir, maxUploadBytes = 10 * 1024 * 1024 } = {}) {
  const resolvedRoot = path.resolve(String(baseDir || './storage'));

  async function resolveCanonicalRoot() {
    try {
      return await fs.realpath(resolvedRoot);
    } catch {
      return resolvedRoot;
    }
  }

  function resolveContainedPath(storageKey) {
    if (typeof storageKey !== 'string' || storageKey.trim().length === 0) {
      throw new ApiError({
        statusCode: HTTP_STATUS.NOT_FOUND,
        code: 'IMAGE_NOT_FOUND',
        message: 'Image reference is unavailable.',
      });
    }
    if (storageKey.includes('\0') || storageKey.startsWith('/') || storageKey.startsWith('\\')) {
      throw new ApiError({
        statusCode: HTTP_STATUS.FORBIDDEN,
        code: 'INVALID_STORAGE_KEY',
        message: 'Image reference is invalid.',
      });
    }
    const candidate = path.resolve(resolvedRoot, ...storageKey.split('/'));
    if (!isWithinRoot(candidate, resolvedRoot)) {
      throw new ApiError({
        statusCode: HTTP_STATUS.FORBIDDEN,
        code: 'INVALID_STORAGE_KEY',
        message: 'Image reference escapes storage boundary.',
      });
    }
    return candidate;
  }

  async function assertRealpathContained(targetPath) {
    const canonicalRoot = await resolveCanonicalRoot();
    try {
      const realTarget = await fs.realpath(targetPath);
      if (!isWithinRoot(realTarget, canonicalRoot)) {
        throw new ApiError({
          statusCode: HTTP_STATUS.FORBIDDEN,
          code: 'INVALID_STORAGE_KEY',
          message: 'Resolved image path escapes storage boundary.',
        });
      }
      return realTarget;
    } catch (error) {
      if (error instanceof ApiError) {
        throw error;
      }
      if (error?.code === 'ENOENT' || error?.code === 'ENOTDIR') {
        return targetPath;
      }
      throw error;
    }
  }

  async function ensureContainedParentDir(fullPath) {
    const parentDir = path.dirname(fullPath);
    await fs.mkdir(parentDir, { recursive: true });
    await assertRealpathContained(parentDir);
  }

  return {
    baseDir: resolvedRoot,

    async saveOriginalImage({ userId, lesionId, recordId, file }) {
      assertSafeSegment(String(userId), 'userId');
      assertSafeSegment(lesionId, 'lesionId');
      assertSafeSegment(recordId, 'recordId');

      const validated = validateUploadedImageFile(file, { maxBytes: maxUploadBytes });
      const storageKey = `originals/${userId}/${lesionId}/${recordId}.${validated.ext}`;
      const fullPath = resolveContainedPath(storageKey);

      await ensureContainedParentDir(fullPath);
      // `wx` ensures an original uploaded image is NEVER overwritten.
      await fs.writeFile(fullPath, file.buffer, { flag: 'wx', mode: 0o600 });

      return {
        storageKey,
        sha256: validated.sha256,
        mimeType: validated.mimeType,
        fileSizeBytes: validated.fileSizeBytes,
        width: null,
        height: null,
        originalFilename: validated.originalFilename,
      };
    },

    async saveComparisonArtifact({ userId, lesionId, comparisonId, artifactName, pngBuffer }) {
      assertSafeSegment(String(userId), 'userId');
      assertSafeSegment(lesionId, 'lesionId');
      assertSafeSegment(comparisonId, 'comparisonId');
      assertSafeSegment(artifactName, 'artifactName');

      if (!Buffer.isBuffer(pngBuffer) || pngBuffer.length === 0) {
        return null;
      }

      const storageKey = `comparisons/${userId}/${lesionId}/${comparisonId}/${artifactName}.png`;
      const fullPath = resolveContainedPath(storageKey);
      await ensureContainedParentDir(fullPath);
      // Exclusive write prevents accidentally overwriting an existing artifact or original.
      await fs.writeFile(fullPath, pngBuffer, { flag: 'wx', mode: 0o600 });
      return storageKey;
    },

    async readImageBuffer(storageKey) {
      const fullPath = resolveContainedPath(storageKey);
      const safePath = await assertRealpathContained(fullPath);
      try {
        const stat = await fs.stat(safePath);
        if (!stat.isFile()) {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'IMAGE_NOT_FOUND',
            message: 'The referenced image file is not accessible.',
          });
        }
        return await fs.readFile(safePath);
      } catch (error) {
        if (error instanceof ApiError) {
          throw error;
        }
        if (error?.code === 'ENOENT' || error?.code === 'ENOTDIR' || error?.code === 'EISDIR') {
          throw new ApiError({
            statusCode: HTTP_STATUS.NOT_FOUND,
            code: 'IMAGE_NOT_FOUND',
            message: 'The referenced image file could not be found or is no longer accessible.',
          });
        }
        throw error;
      }
    },

    async exists(storageKey) {
      try {
        const fullPath = resolveContainedPath(storageKey);
        const safePath = await assertRealpathContained(fullPath);
        const stat = await fs.stat(safePath);
        return stat.isFile();
      } catch {
        return false;
      }
    },

    /**
     * Delete a newly written file safely during compensating rollback.
     * Re-throws unexpected filesystem errors (other than ENOENT) so callers can log them.
     */
    async deleteIfExists(storageKey) {
      const fullPath = resolveContainedPath(storageKey);
      const safePath = await assertRealpathContained(fullPath);
      try {
        await fs.unlink(safePath);
        return true;
      } catch (error) {
        if (error?.code === 'ENOENT') {
          return false;
        }
        throw error;
      }
    },
  };
}
