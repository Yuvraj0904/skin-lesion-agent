import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { createGeneralRateLimiter } from '../src/middleware/rateLimiter.js';
import { sanitizeRequest, sanitizeValue } from '../src/middleware/sanitize.js';
import { rejectUnexpectedQueryParams } from '../src/validators/common.validator.js';

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5000',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'error',
    ...overrides,
  });
}

const silentLogger = {
  debug() {},
  info() {},
  warn() {},
  error() {},
};

describe('Backend Health, Security & Validation', () => {
  it('GET /api/health returns structured health response with Helmet security headers', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: silentLogger });

    const response = await request(app).get('/api/health').expect(200);

    assert.equal(response.body.success, true);
    assert.equal(response.body.data.service, 'backend');
    assert.equal(response.body.data.environment, 'test');
    assert.equal(typeof response.body.data.uptimeSeconds, 'number');
    assert.equal(response.body.data.dependencies.mongodb.status, 'disconnected');

    assert.equal(response.headers['x-content-type-options'], 'nosniff');
    assert.equal(response.headers['x-powered-by'], undefined);
    assert.ok(response.headers['content-security-policy']);
    assert.ok(response.headers['x-request-id']);
  });

  it('rejects unexpected and operator query parameters on GET /api/health', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: silentLogger });

    const response = await request(app).get('/api/health?unexpected=1').expect(400);
    assert.equal(response.body.success, false);
    assert.equal(response.body.error.code, 'VALIDATION_ERROR');
    assert.equal(response.body.error.stack, undefined);

    const operatorResponse = await request(app).get('/api/health?filter[$ne]=1').expect(400);
    assert.equal(operatorResponse.body.error.code, 'VALIDATION_ERROR');
  });

  it('returns 404 without stack traces and never logs or echoes query strings', async () => {
    const logged = [];
    const spyLogger = {
      debug() {},
      info(msg, meta) {
        logged.push({ msg, meta });
      },
      warn(msg, meta) {
        logged.push({ msg, meta });
      },
      error(msg, meta) {
        logged.push({ msg, meta });
      },
    };
    const env = createTestEnv();
    const app = createApp({ env, logger: spyLogger });

    const response = await request(app)
      .get('/api/non-existent?token=superSensitiveQuerySecret')
      .expect(404);

    assert.equal(response.body.success, false);
    assert.equal(response.body.error.code, 'RESOURCE_NOT_FOUND');
    assert.equal(response.body.error.message.includes('superSensitiveQuerySecret'), false);
    assert.equal(JSON.stringify(logged).includes('superSensitiveQuerySecret'), false);
  });

  it('enforces CORS allowlist', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: silentLogger });

    const allowed = await request(app)
      .get('/api/health')
      .set('Origin', 'http://localhost:5173')
      .expect(200);
    assert.equal(allowed.headers['access-control-allow-origin'], 'http://localhost:5173');

    const denied = await request(app)
      .get('/api/health')
      .set('Origin', 'https://malicious.example.com')
      .expect(403);
    assert.equal(denied.body.error.code, 'CORS_ORIGIN_DENIED');
  });

  it('enforces API rate limiting', async () => {
    const env = createTestEnv();
    const strictLimiter = createGeneralRateLimiter(env, { windowMs: 60000, max: 2 });
    const app = createApp({ env, logger: silentLogger, rateLimiter: strictLimiter });

    await request(app).get('/api/health').expect(200);
    await request(app).get('/api/health').expect(200);

    const limited = await request(app).get('/api/health').expect(429);
    assert.equal(limited.body.success, false);
    assert.equal(limited.body.error.code, 'RATE_LIMIT_EXCEEDED');
  });
});

describe('NoSQL Sanitization & Strict Query Validation', () => {
  it('does not mutate req.query and exposes read-only sanitizedQuery', () => {
    const originalQuery = Object.freeze({ page: '1', $where: 'bad' });
    const req = {
      body: { email: 'jane.doe@example.com' },
      params: { id: 'abc' },
      query: originalQuery,
    };

    sanitizeRequest(req, {}, () => {});

    assert.equal(req.query, originalQuery);
    assert.equal(req.query.$where, 'bad');
    assert.deepEqual(req.sanitizedQuery, { page: '1' });
  });

  it('preserves legitimate dotted values while stripping operators in nested objects and arrays', () => {
    const payload = {
      email: 'jane.doe@example.com',
      imageName: 'lesion.v2.png',
      diameterMm: '4.5',
      nested: {
        $gt: 0,
        'profile.role': 'admin',
        notes: 'border irregular; v1.2',
      },
      items: [
        { label: 'nevus.benign', $ne: '' },
        { safe: 'ok' },
      ],
    };

    const cleaned = sanitizeValue(payload);
    assert.deepEqual(cleaned, {
      email: 'jane.doe@example.com',
      imageName: 'lesion.v2.png',
      diameterMm: '4.5',
      nested: {
        notes: 'border irregular; v1.2',
      },
      items: [{ label: 'nevus.benign' }, { safe: 'ok' }],
    });
  });

  it('blocks prototype-pollution keys without modifying Object.prototype', () => {
    const malicious = JSON.parse(
      '{"__proto__":{"polluted":true},"constructor":{"prototype":{"polluted":true}},"prototype":{"x":1},"safe":"value"}',
    );
    const cleaned = sanitizeValue(malicious);

    assert.deepEqual(cleaned, { safe: 'value' });
    assert.equal(({}).polluted, undefined);
    assert.equal(Object.hasOwn(cleaned, 'constructor'), false);
    assert.equal(Object.hasOwn(cleaned, 'prototype'), false);
  });

  it('rejects allowlisted query params that contain nested operator objects', () => {
    const validate = rejectUnexpectedQueryParams(['page']);
    const validErrors = validate({ page: '2' });
    assert.equal(validErrors.length, 0);

    const operatorErrors = validate({ page: { $ne: '1' } });
    assert.ok(operatorErrors.length > 0);
  });
});
