import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import { ConfigurationError, loadEnv } from '../src/config/env.js';
import {
  createLogger,
  redactSensitiveData,
  redactString,
  sanitizeRequestPath,
} from '../src/utils/logger.js';

const VALID_BASE_ENV = {
  NODE_ENV: 'development',
  PORT: '5000',
  MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent',
  JWT_SECRET: 'dev_test_secret_at_least_16_chars',
  FRONTEND_URL: 'http://localhost:5173',
  AGENT_SERVICE_URL: 'http://localhost:8000',
};

const STRONG_PROD_SECRET = '9fK!mP2xQ7#vL4wZ8@nR6tB3yD5hJ1cN';

describe('Backend Environment Validation', () => {
  it('loads valid environment configuration', () => {
    const env = loadEnv(VALID_BASE_ENV);
    assert.equal(env.port, 5000);
    assert.equal(env.nodeEnv, 'development');
    assert.deepEqual(env.corsAllowedOrigins, ['http://localhost:5173']);
    assert.equal(env.agentServiceUrl, 'http://localhost:8000');
  });

  it('fails when MONGODB_URI is missing or has invalid protocol', () => {
    const { MONGODB_URI: _removed, ...incomplete } = VALID_BASE_ENV;
    assert.throws(() => loadEnv(incomplete), ConfigurationError);
    assert.throws(
      () => loadEnv({ ...VALID_BASE_ENV, MONGODB_URI: 'postgres://localhost:5432/db' }),
      ConfigurationError,
    );
  });

  it('rejects weak, placeholder, or low-entropy JWT_SECRET in production without leaking secret', () => {
    const lowEntropy = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    assert.throws(
      () =>
        loadEnv({
          ...VALID_BASE_ENV,
          NODE_ENV: 'production',
          COOKIE_SECURE: 'true',
          JWT_SECRET: lowEntropy,
        }),
      (err) => {
        assert.ok(err instanceof ConfigurationError);
        assert.equal(err.message.includes(lowEntropy), false);
        return true;
      },
    );

    assert.throws(
      () =>
        loadEnv({
          ...VALID_BASE_ENV,
          NODE_ENV: 'production',
          COOKIE_SECURE: 'true',
          JWT_SECRET: 'replace_with_a_cryptographically_random_secret_at_least_32_chars',
        }),
      ConfigurationError,
    );
  });

  it('enforces COOKIE_SECURE=true and valid TRUST_PROXY in production', () => {
    assert.throws(
      () =>
        loadEnv({
          ...VALID_BASE_ENV,
          NODE_ENV: 'production',
          JWT_SECRET: STRONG_PROD_SECRET,
          COOKIE_SECURE: 'false',
        }),
      ConfigurationError,
    );

    assert.throws(
      () =>
        loadEnv({
          ...VALID_BASE_ENV,
          NODE_ENV: 'production',
          JWT_SECRET: STRONG_PROD_SECRET,
          COOKIE_SECURE: 'true',
          TRUST_PROXY: '99',
        }),
      ConfigurationError,
    );

    const validProd = loadEnv({
      ...VALID_BASE_ENV,
      NODE_ENV: 'production',
      JWT_SECRET: STRONG_PROD_SECRET,
      COOKIE_SECURE: 'true',
      TRUST_PROXY: '1',
    });
    assert.equal(validProd.cookie.secure, true);
    assert.equal(validProd.trustProxy, 1);
  });

  it('strictly validates FRONTEND_URL origins and rejects paths, queries, fragments, and credentials', () => {
    const badOrigins = [
      'not-a-valid-url',
      'ftp://localhost:5173',
      'http://localhost:5173/',
      'http://localhost:5173/app',
      'http://localhost:5173?token=123',
      'http://localhost:5173#frag',
      'http://user:pass@localhost:5173',
    ];

    for (const badOrigin of badOrigins) {
      assert.throws(
        () => loadEnv({ ...VALID_BASE_ENV, FRONTEND_URL: badOrigin }),
        ConfigurationError,
        `Expected FRONTEND_URL "${badOrigin}" to be rejected`,
      );
    }
  });

  it('rejects credentials, queries, and fragments in AGENT_SERVICE_URL', () => {
    for (const badUrl of [
      'http://user:secret@localhost:8000',
      'http://localhost:8000?key=abc',
      'http://localhost:8000#section',
    ]) {
      assert.throws(
        () => loadEnv({ ...VALID_BASE_ENV, AGENT_SERVICE_URL: badUrl }),
        ConfigurationError,
      );
    }
  });
});

describe('Sensitive Data Redaction & Path Sanitization', () => {
  it('redacts passwords, cookies, authorization headers, JWTs, API keys, and credentials', () => {
    const sanitized = redactSensitiveData({
      user: 'alice',
      password: 'super-secret-password',
      headers: {
        authorization: 'Bearer headerToken123',
        cookie: 'session=xyz123',
        'set-cookie': 'auth=abc; HttpOnly',
      },
      nested: {
        jwtToken: 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.signaturePart',
        geminiApiKey: 'AIzaSyDummySecretValue1234567890',
      },
    });

    assert.equal(sanitized.user, 'alice');
    assert.equal(sanitized.password, '[REDACTED]');
    assert.equal(sanitized.headers.authorization, '[REDACTED]');
    assert.equal(sanitized.headers.cookie, '[REDACTED]');
    assert.equal(sanitized.headers['set-cookie'], '[REDACTED]');
    assert.equal(sanitized.nested.jwtToken, '[REDACTED]');
    assert.equal(sanitized.nested.geminiApiKey, '[REDACTED]');
  });

  it('redacts MongoDB/HTTP URI passwords, Basic/Bearer tokens, and Error metadata', () => {
    const raw =
      'Failed mongodb+srv://admin:SuperSecretPass@cluster0.mongodb.net/app https://svc:pw123@api.local Basic dXNlcjpwYXNz Bearer mySecretToken123';
    const redacted = redactString(raw);
    assert.equal(redacted.includes('SuperSecretPass'), false);
    assert.equal(redacted.includes('pw123'), false);
    assert.equal(redacted.includes('dXNlcjpwYXNz'), false);
    assert.equal(redacted.includes('mySecretToken123'), false);

    const err = new Error('Auth failed with Bearer secretJwt123');
    err.config = { headers: { Authorization: 'Bearer shouldNotAppear' } };
    const safeErr = redactSensitiveData(err);
    assert.equal(JSON.stringify(safeErr).includes('shouldNotAppear'), false);
    assert.equal(JSON.stringify(safeErr).includes('secretJwt123'), false);
  });

  it('strips query strings, fragments, and control characters from request paths', () => {
    assert.equal(
      sanitizeRequestPath('/api/reset?token=secret123&password=abc#frag\r\nInjected'),
      '/api/reset',
    );
    assert.equal(sanitizeRequestPath('/api/items\nFAKE_LOG_ENTRY'), '/api/itemsFAKE_LOG_ENTRY');
  });

  it('logs sanitized structured JSON without exposing sensitive metadata', () => {
    const captured = [];
    const originalLog = console.log;
    console.log = (entry) => captured.push(entry);
    try {
      const logger = createLogger({ service: 'backend-test', level: 'info' });
      logger.info('Audit event', {
        cookie: 'secret-cookie',
        authorization: 'Bearer secret-token',
        path: sanitizeRequestPath('/api/health?secret=123'),
      });
    } finally {
      console.log = originalLog;
    }

    assert.equal(captured.length, 1);
    const parsed = JSON.parse(captured[0]);
    assert.equal(parsed.meta.cookie, '[REDACTED]');
    assert.equal(parsed.meta.authorization, '[REDACTED]');
    assert.equal(parsed.meta.path, '/api/health');
    assert.equal(captured[0].includes('secret-cookie'), false);
    assert.equal(captured[0].includes('secret-token'), false);
  });
});
