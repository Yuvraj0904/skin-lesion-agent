import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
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
    assert.equal(env.rateLimit.analysisMaxRequests, 10);
  });

  it('L3: validates ANALYSIS_RATE_LIMIT_MAX_REQUESTS independently from AUTH_RATE_LIMIT_MAX_REQUESTS', async () => {
    const defaulted = loadEnv(VALID_BASE_ENV);
    assert.equal(defaulted.rateLimit.analysisMaxRequests, 10);

    for (const validValue of ['1', '25', '1000']) {
      const overridden = loadEnv({
        ...VALID_BASE_ENV,
        AUTH_RATE_LIMIT_MAX_REQUESTS: '5',
        ANALYSIS_RATE_LIMIT_MAX_REQUESTS: validValue,
      });
      assert.equal(overridden.rateLimit.authMaxRequests, 5);
      assert.equal(overridden.rateLimit.analysisMaxRequests, Number(validValue));
    }

    for (const invalid of ['0', '-1', 'abc', '1001', '5.5', '   ']) {
      assert.throws(
        () => loadEnv({ ...VALID_BASE_ENV, ANALYSIS_RATE_LIMIT_MAX_REQUESTS: invalid }),
        ConfigurationError,
        `Expected invalid ANALYSIS_RATE_LIMIT_MAX_REQUESTS "${invalid}" to throw`,
      );
    }

    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
    const composeContent = await fs.readFile(path.join(repoRoot, 'docker-compose.yml'), 'utf8');
    const envExampleContent = await fs.readFile(path.join(repoRoot, '.env.example'), 'utf8');
    assert.ok(
      composeContent.includes('ANALYSIS_RATE_LIMIT_MAX_REQUESTS: ${ANALYSIS_RATE_LIMIT_MAX_REQUESTS:-10}'),
      'docker-compose.yml must forward ANALYSIS_RATE_LIMIT_MAX_REQUESTS with default 10',
    );
    assert.ok(
      composeContent.includes('AUTH_RATE_LIMIT_MAX_REQUESTS: ${AUTH_RATE_LIMIT_MAX_REQUESTS:-10}'),
      'docker-compose.yml must forward AUTH_RATE_LIMIT_MAX_REQUESTS independently with default 10',
    );
    assert.ok(
      envExampleContent.includes('ANALYSIS_RATE_LIMIT_MAX_REQUESTS=10'),
      'Root .env.example must document ANALYSIS_RATE_LIMIT_MAX_REQUESTS=10',
    );
  });

  it('validates AGENT_ANALYSIS_TIMEOUT_MS independently and verifies docker-compose forwarding', async () => {
    const defaulted = loadEnv(VALID_BASE_ENV);
    assert.equal(defaulted.agentServiceTimeoutMs, 30000);
    assert.equal(defaulted.agentAnalysisTimeoutMs, 105000);

    const custom = loadEnv({
      ...VALID_BASE_ENV,
      AGENT_SERVICE_TIMEOUT_MS: '20000',
      AGENT_ANALYSIS_TIMEOUT_MS: '110000',
    });
    assert.equal(custom.agentServiceTimeoutMs, 20000);
    assert.equal(custom.agentAnalysisTimeoutMs, 110000);

    for (const invalid of ['1000', '200000', 'abc', '0']) {
      assert.throws(
        () => loadEnv({ ...VALID_BASE_ENV, AGENT_ANALYSIS_TIMEOUT_MS: invalid }),
        ConfigurationError,
        `Expected invalid AGENT_ANALYSIS_TIMEOUT_MS "${invalid}" to throw`,
      );
    }

    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
    const composeContent = await fs.readFile(path.join(repoRoot, 'docker-compose.yml'), 'utf8');
    const rootExample = await fs.readFile(path.join(repoRoot, '.env.example'), 'utf8');
    for (const line of [
      'REQUEST_TIMEOUT_SECONDS: ${REQUEST_TIMEOUT_SECONDS:-30}',
      'AGENT_REQUEST_TIMEOUT_SECONDS: ${AGENT_REQUEST_TIMEOUT_SECONDS:-90}',
      'GEMINI_TIMEOUT_SECONDS: ${GEMINI_TIMEOUT_SECONDS:-35.0}',
      'GEMINI_MAX_RETRIES: ${GEMINI_MAX_RETRIES:-2}',
      'AGENT_SERVICE_TIMEOUT_MS: ${AGENT_SERVICE_TIMEOUT_MS:-30000}',
      'AGENT_ANALYSIS_TIMEOUT_MS: ${AGENT_ANALYSIS_TIMEOUT_MS:-105000}',
    ]) {
      assert.ok(composeContent.includes(line), `docker-compose.yml missing: ${line}`);
    }
    assert.ok(rootExample.includes('AGENT_ANALYSIS_TIMEOUT_MS=105000'));
    assert.ok(rootExample.includes('AGENT_REQUEST_TIMEOUT_SECONDS=90'));
  });

  it('fails when MONGODB_URI is missing or has invalid protocol', () => {
    const { MONGODB_URI: _removed, ...incomplete } = VALID_BASE_ENV;
    assert.throws(() => loadEnv(incomplete), ConfigurationError);
    assert.throws(
      () => loadEnv({ ...VALID_BASE_ENV, MONGODB_URI: 'postgres://localhost:5432/db' }),
      ConfigurationError,
    );
  });

  it('accepts valid local, Docker service, IPv4, IPv6, replica-set, and MongoDB Atlas URIs', () => {
    const validUris = [
      'mongodb://localhost:27017/skin_lesion_agent',
      'mongodb://127.0.0.1:27017/skin_lesion_agent',
      'mongodb://dev_user:dev_pass@mongodb:27017/skin_lesion_agent?authSource=admin',
      'mongodb://auth_user@mongodb:27017/skin_lesion_agent?authMechanism=MONGODB-X509',
      'mongodb+srv://atlas_user:atlas_pass@cluster0.abcde.mongodb.net/skin_lesion_agent?retryWrites=true&w=majority',
      'mongodb+srv://atlas_user:atlas_pass@cluster0.abcde.mongodb.net/?appName=Cluster0',
      'mongodb://host1:27017,host2:27017/skin_lesion_agent?replicaSet=rs0',
      'mongodb://10.0.0.1:27017,10.0.0.2:27018/skin_lesion_agent?replicaSet=rs0',
      'mongodb://[::1]:27017/skin_lesion_agent',
      'mongodb://[2001:db8::1]/skin_lesion_agent',
    ];

    for (const uri of validUris) {
      const env = loadEnv({ ...VALID_BASE_ENV, MONGODB_URI: uri });
      assert.equal(env.mongodbUri, uri);
    }
  });

  it('rejects malformed MongoDB URIs without leaking credentials in error messages', () => {
    const malformedUris = [
      'mongodb://',
      'mongodb+srv://',
      'mongodb:///skin_lesion_agent',
      'mongodb://user:superSecret123@/skin_lesion_agent',
      'mongodb://:superSecret123@localhost:27017/db',
      'mongodb://user:@localhost:27017/db',
      'mongodb://user:super:Secret123@localhost:27017/db',
      'mongodb://@localhost:27017/db',
      'mongodb://user@extra@localhost:27017/db',
      'mongodb+srv://user:superSecret123@cluster0.mongodb.net:27017/db',
      'mongodb+srv://cluster1.mongodb.net,cluster2.mongodb.net/db',
      'mongodb+srv://127.0.0.1/db',
      'mongodb+srv://[::1]/db',
      'mongodb://[not-ipv6]:27017/db',
      'mongodb://[2001::1::1]:27017/db',
      'mongodb://[::1/db',
      'mongodb://::1/db',
      'mongodb://host]:27017/db',
      'mongodb://[[::1]]:27017/db',
      'mongodb://999.1.1.1:27017/db',
      'mongodb://1.2.3.4.5:27017/db',
      'mongodb://host..name:27017/db',
      'mongodb://-badhost:27017/db',
      'mongodb://localhost:0/db',
      'mongodb://localhost:99999/db',
      'mongodb://localhost:abc/db',
      'mongodb://localhost:/db',
      'mongodb://host1:27017,/db',
      'mongodb://local host:27017/db',
      'mongodb://user:superSecret123@localhost:27017/db#fragment',
    ];

    for (const uri of malformedUris) {
      assert.throws(
        () => loadEnv({ ...VALID_BASE_ENV, MONGODB_URI: uri }),
        (err) => {
          assert.ok(err instanceof ConfigurationError);
          assert.equal(err.message.includes('superSecret123'), false);
          assert.equal(err.message.includes(uri), false);
          return true;
        },
        `Expected malformed MONGODB_URI "${uri}" to be rejected`,
      );
    }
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
