import { HTTP_STATUS } from '../constants/httpStatus.js';
import { ApiError } from '../utils/ApiError.js';

const MAX_TEXT_FIELDS = 20;
const MAX_TEXT_FIELD_BYTES = 16 * 1024;
const MULTIPART_OVERHEAD_BYTES = 128 * 1024;

function extractBoundary(contentType) {
  if (typeof contentType !== 'string') {
    return null;
  }
  const match = contentType.match(/boundary=(?:"([^"]+)"|([^;\s]+))/i);
  const boundary = match ? (match[1] || match[2] || '').trim() : '';
  if (!boundary || boundary.length > 200) {
    return null;
  }
  return boundary;
}

function parseContentDisposition(headerValue) {
  const nameMatch = headerValue.match(/\bname="([^"]*)"/i);
  const filenameMatch = headerValue.match(/\bfilename="([^"]*)"/i);
  return {
    name: nameMatch ? nameMatch[1] : null,
    filename: filenameMatch ? filenameMatch[1] : null,
  };
}

function parsePartHeaders(headerBlock) {
  const headers = {};
  const lines = headerBlock.split('\r\n');
  for (const line of lines) {
    const colon = line.indexOf(':');
    if (colon <= 0) continue;
    const key = line.slice(0, colon).trim().toLowerCase();
    const value = line.slice(colon + 1).trim();
    headers[key] = value;
  }
  return headers;
}

function parseMultipartBuffer(buffer, boundary, { fileFieldName, maxFileBytes }) {
  const boundaryBuf = Buffer.from(`--${boundary}`);
  const headerSep = Buffer.from('\r\n\r\n');
  const fields = {};
  let file = null;
  let fieldCount = 0;

  let cursor = buffer.indexOf(boundaryBuf);
  if (cursor === -1) {
    throw new ApiError({
      statusCode: HTTP_STATUS.BAD_REQUEST,
      code: 'MALFORMED_MULTIPART',
      message: 'Multipart request body is malformed.',
    });
  }

  while (cursor !== -1) {
    const afterBoundary = cursor + boundaryBuf.length;
    if (afterBoundary + 2 <= buffer.length && buffer[afterBoundary] === 0x2d && buffer[afterBoundary + 1] === 0x2d) {
      // Closing boundary `--boundary--`
      break;
    }

    let partStart = afterBoundary;
    if (partStart + 2 <= buffer.length && buffer[partStart] === 0x0d && buffer[partStart + 1] === 0x0a) {
      partStart += 2;
    }

    const nextBoundary = buffer.indexOf(boundaryBuf, partStart);
    if (nextBoundary === -1) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'MALFORMED_MULTIPART',
        message: 'Multipart request body ended unexpectedly.',
      });
    }

    // Strip trailing CRLF before next boundary
    let partEnd = nextBoundary;
    if (partEnd >= 2 && buffer[partEnd - 2] === 0x0d && buffer[partEnd - 1] === 0x0a) {
      partEnd -= 2;
    }

    const headerEnd = buffer.indexOf(headerSep, partStart);
    if (headerEnd === -1 || headerEnd > partEnd) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'MALFORMED_MULTIPART',
        message: 'Multipart part headers are malformed.',
      });
    }

    const rawHeaders = buffer.subarray(partStart, headerEnd).toString('utf8');
    const headers = parsePartHeaders(rawHeaders);
    const bodyStart = headerEnd + headerSep.length;
    const partBody = buffer.subarray(bodyStart, partEnd);

    const disposition = headers['content-disposition'] || '';
    const { name, filename } = parseContentDisposition(disposition);
    if (!name) {
      throw new ApiError({
        statusCode: HTTP_STATUS.BAD_REQUEST,
        code: 'MALFORMED_MULTIPART',
        message: 'Multipart part is missing a field name.',
      });
    }

    if (filename !== null) {
      if (name !== fileFieldName) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'UNEXPECTED_FILE_FIELD',
          message: `Unexpected file field "${name}". Expected "${fileFieldName}".`,
        });
      }
      if (file !== null) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'MULTIPLE_FILES_NOT_ALLOWED',
          message: 'Only a single image file upload is permitted per request.',
        });
      }
      if (partBody.length === 0 && filename === '') {
        // Ignore unselected empty browser file input (treated as no file attached).
        cursor = nextBoundary;
        continue;
      }
      if (partBody.length > maxFileBytes) {
        throw new ApiError({
          statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
          code: 'FILE_TOO_LARGE',
          message: `Uploaded image exceeds the maximum allowed size of ${Math.round(maxFileBytes / (1024 * 1024))} MB.`,
        });
      }
      file = {
        fieldname: name,
        originalname: filename,
        mimetype: headers['content-type'] || 'application/octet-stream',
        buffer: Buffer.from(partBody),
        size: partBody.length,
      };
    } else {
      fieldCount += 1;
      if (fieldCount > MAX_TEXT_FIELDS) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'TOO_MANY_FIELDS',
          message: 'Too many form fields in upload request.',
        });
      }
      if (partBody.length > MAX_TEXT_FIELD_BYTES) {
        throw new ApiError({
          statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
          code: 'FIELD_TOO_LARGE',
          message: `Form field "${name}" exceeds the maximum allowed length.`,
        });
      }
      if (name === '__proto__' || name === 'constructor' || name === 'prototype' || name.startsWith('$') || name.includes('.')) {
        throw new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'VALIDATION_ERROR',
          message: 'Form contains prohibited field names.',
        });
      }
      fields[name] = partBody.toString('utf8');
    }

    cursor = nextBoundary;
  }

  return { fields, file };
}

/**
 * Zero-dependency, bounded multipart/form-data parser middleware for single image uploads.
 * Passes non-multipart requests (e.g. JSON bodies) straight through unless `required` is true.
 */
export function createSingleImageUploadMiddleware({
  fieldName = 'image',
  maxFileBytes = 10 * 1024 * 1024,
  required = false,
} = {}) {
  const maxRequestBytes = maxFileBytes + MULTIPART_OVERHEAD_BYTES;

  return function parseImageUpload(req, _res, next) {
    const contentType = String(req.headers['content-type'] || '');
    if (!contentType.toLowerCase().startsWith('multipart/form-data')) {
      if (required) {
        return next(
          new ApiError({
            statusCode: HTTP_STATUS.BAD_REQUEST,
            code: 'IMAGE_REQUIRED',
            message: 'Request must be multipart/form-data containing an image file.',
          }),
        );
      }
      return next();
    }

    const boundary = extractBoundary(contentType);
    if (!boundary) {
      return next(
        new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'MALFORMED_MULTIPART',
          message: 'Missing multipart boundary in Content-Type header.',
        }),
      );
    }

    const declaredLength = Number.parseInt(String(req.headers['content-length'] || ''), 10);
    if (Number.isFinite(declaredLength) && declaredLength > maxRequestBytes) {
      return next(
        new ApiError({
          statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
          code: 'FILE_TOO_LARGE',
          message: `Upload request exceeds the maximum allowed size of ${Math.round(maxFileBytes / (1024 * 1024))} MB.`,
        }),
      );
    }

    const chunks = [];
    let totalBytes = 0;
    let finished = false;

    const fail = (error) => {
      if (finished) return;
      finished = true;
      next(error);
    };

    req.on('data', (chunk) => {
      if (finished) return;
      totalBytes += chunk.length;
      if (totalBytes > maxRequestBytes) {
        req.resume();
        fail(
          new ApiError({
            statusCode: HTTP_STATUS.PAYLOAD_TOO_LARGE,
            code: 'FILE_TOO_LARGE',
            message: `Upload request exceeds the maximum allowed size of ${Math.round(maxFileBytes / (1024 * 1024))} MB.`,
          }),
        );
        return;
      }
      chunks.push(chunk);
    });

    req.on('error', () => {
      fail(
        new ApiError({
          statusCode: HTTP_STATUS.BAD_REQUEST,
          code: 'UPLOAD_READ_ERROR',
          message: 'Failed to read uploaded file stream.',
        }),
      );
    });

    req.on('end', () => {
      if (finished) return;
      finished = true;
      try {
        const buffer = Buffer.concat(chunks, totalBytes);
        const { fields, file } = parseMultipartBuffer(buffer, boundary, {
          fileFieldName: fieldName,
          maxFileBytes,
        });
        req.body = fields;
        req.uploadedImage = file;
        next();
      } catch (error) {
        next(error);
      }
    });
  };
}
