import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import { describe, it } from 'node:test';
import bcrypt from 'bcryptjs';
import mongoose from 'mongoose';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME, buildAuthCookieOptions } from '../src/constants/security.js';
import { createStrictRateLimiter } from '../src/middleware/rateLimiter.js';
import { BCRYPT_SALT_ROUNDS, User } from '../src/models/user.model.js';
import { loginUser } from '../src/services/auth.service.js';
import { ApiError } from '../src/utils/ApiError.js';
import { signAuthToken, verifyAuthToken } from '../src/utils/jwt.js';
import { validateLoginBody } from '../src/validators/auth.validator.js';

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5056',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'debug',
    AUTH_RATE_LIMIT_MAX_REQUESTS: '10',
    ...overrides,
  });
}

function createSpyLogger() {
  const entries = [];
  return {
    entries,
    debug(message, meta) {
      entries.push({ level: 'debug', message, meta });
    },
    info(message, meta) {
      entries.push({ level: 'info', message, meta });
    },
    warn(message, meta) {
      entries.push({ level: 'warn', message, meta });
    },
    error(message, meta) {
      entries.push({ level: 'error', message, meta });
    },
  };
}

function withStubbedUserCollection(handlers, fn) {
  const original = {
    insertOne: User.collection.insertOne,
    findOne: User.collection.findOne,
  };

  if (handlers.insertOne) {
    User.collection.insertOne = handlers.insertOne;
  }
  if (handlers.findOne) {
    User.collection.findOne = handlers.findOne;
  }

  return Promise.resolve()
    .then(fn)
    .finally(() => {
      User.collection.insertOne = original.insertOne;
      User.collection.findOne = original.findOne;
    });
}

function parseSetCookieHeader(setCookieHeaders, cookieName) {
  assert.ok(Array.isArray(setCookieHeaders) && setCookieHeaders.length > 0);
  const target = setCookieHeaders.find((header) => header.startsWith(`${cookieName}=`));
  assert.ok(target, `Expected Set-Cookie header for "${cookieName}"`);

  const segments = target.split(';').map((part) => part.trim());
  const [nameValue, ...attributes] = segments;
  const separatorIndex = nameValue.indexOf('=');
  const value = decodeURIComponent(nameValue.slice(separatorIndex + 1));

  const attrs = {};
  for (const attr of attributes) {
    const eqIdx = attr.indexOf('=');
    if (eqIdx === -1) {
      attrs[attr.toLowerCase()] = true;
    } else {
      attrs[attr.slice(0, eqIdx).trim().toLowerCase()] = attr.slice(eqIdx + 1).trim();
    }
  }

  return { raw: target, value, attrs };
}

async function createStoredUserRecord({
  name = 'Dr. Alice Smith',
  email = 'alice@example.com',
  password = 'ValidPassword123!',
} = {}) {
  const passwordHash = await bcrypt.hash(password, BCRYPT_SALT_ROUNDS);
  const now = new Date('2026-12-01T10:00:00.000Z');
  return {
    _id: new mongoose.Types.ObjectId(),
    name,
    email,
    password: passwordHash,
    createdAt: now,
    updatedAt: now,
  };
}

describe('User Login API — POST /api/auth/login (Phase 2.4)', () => {
  it('1. authenticates a valid user, returns 200 with safe public user DTO, and sets HttpOnly JWT cookie', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const plaintextPassword = 'StrongPassword123!';
    const storedUser = await createStoredUserRecord({
      name: 'Dr. Alice Smith',
      email: 'alice.smith@example.com',
      password: plaintextPassword,
    });

    await withStubbedUserCollection(
      {
        findOne: async (filter, options) => {
          assert.equal(filter.email, 'alice.smith@example.com');
          assert.equal(options?.projection?.password, undefined);
          return { ...storedUser };
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice.smith@example.com',
            password: plaintextPassword,
          })
          .expect(200);

        assert.equal(res.body.success, true);
        assert.equal(res.body.message, 'User logged in successfully.');
        assert.deepEqual(Object.keys(res.body.data), ['user']);
        assert.deepEqual(Object.keys(res.body.data.user).sort(), [
          'createdAt',
          'email',
          'id',
          'name',
          'updatedAt',
        ]);
        assert.equal(res.body.data.user.id, String(storedUser._id));
        assert.equal(res.body.data.user.name, 'Dr. Alice Smith');
        assert.equal(res.body.data.user.email, 'alice.smith@example.com');
        assert.equal(res.body.data.user.createdAt, storedUser.createdAt.toISOString());
        assert.equal(res.body.data.user.updatedAt, storedUser.updatedAt.toISOString());

        const parsedCookie = parseSetCookieHeader(res.headers['set-cookie'], AUTH_COOKIE_NAME);
        assert.equal(parsedCookie.attrs.httponly, true);
        assert.equal(parsedCookie.attrs.path, '/');
        assert.equal(parsedCookie.attrs.samesite, 'Lax');
        assert.equal(parsedCookie.attrs['max-age'], String(Math.floor(env.cookie.maxAgeMs / 1000)));
        assert.equal(parsedCookie.attrs.secure, undefined);

        const claims = verifyAuthToken(parsedCookie.value, env.jwtSecret);
        assert.equal(claims.sub, String(storedUser._id));
        assert.equal(claims.exp - claims.iat, Math.floor(env.cookie.maxAgeMs / 1000));

        assert.equal(res.headers['x-content-type-options'], 'nosniff');
        assert.ok(res.headers['x-request-id']);
      },
    );
  });

  it('2. returns identical generic 401 response for unknown email and incorrect password without setting cookies', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: 'CorrectPassword123!',
    });

    let unknownRes;
    await withStubbedUserCollection(
      {
        findOne: async () => null,
      },
      async () => {
        unknownRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'missing@example.com',
            password: 'CorrectPassword123!',
          })
          .expect(401);
      },
    );

    let wrongPassRes;
    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        wrongPassRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: 'WrongPassword999!',
          })
          .expect(401);
      },
    );

    for (const res of [unknownRes, wrongPassRes]) {
      assert.equal(res.body.success, false);
      assert.equal(res.body.error.code, 'INVALID_CREDENTIALS');
      assert.equal(res.body.error.message, 'Invalid email or password.');
      assert.equal(res.body.error.stack, undefined);
      assert.equal(res.body.error.details, undefined);
      assert.equal(res.headers['set-cookie'], undefined);
    }

    assert.equal(unknownRes.status, wrongPassRes.status);
    assert.equal(unknownRes.body.error.code, wrongPassRes.body.error.code);
    assert.equal(unknownRes.body.error.message, wrongPassRes.body.error.message);
  });

  it('3. normalizes email consistently with registration during lookup', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const storedUser = await createStoredUserRecord({
      email: 'alice.smith+derm@sub.example.com',
      password: 'ValidPassword123!',
    });
    const lookupFilters = [];

    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          lookupFilters.push(filter);
          return filter.email === storedUser.email ? { ...storedUser } : null;
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/login')
          .send({
            email: '  Alice.Smith+Derm@Sub.Example.COM  ',
            password: 'ValidPassword123!',
          })
          .expect(200);

        assert.deepEqual(lookupFilters, [{ email: 'alice.smith+derm@sub.example.com' }]);
        assert.equal(res.body.data.user.email, 'alice.smith+derm@sub.example.com');
      },
    );
  });

  it('4. preserves exact password characters without trimming leading or trailing whitespace', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const paddedPassword = '  KeepSpacesPassword123!  ';
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: paddedPassword,
    });

    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: paddedPassword,
          })
          .expect(200);

        const trimmedAttempt = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: paddedPassword.trim(),
          })
          .expect(401);

        assert.equal(trimmedAttempt.body.error.code, 'INVALID_CREDENTIALS');
        assert.equal(trimmedAttempt.headers['set-cookie'], undefined);
      },
    );
  });

  it('5. rejects missing, empty, non-string, malformed inputs, and malformed/oversized payloads before DB calls', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv({ AUTH_RATE_LIMIT_MAX_REQUESTS: '50' });
    const app = createApp({ env, logger });
    let dbCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        const emptyRes = await request(app).post('/api/auth/login').send({}).expect(400);
        assert.equal(emptyRes.body.error.code, 'VALIDATION_ERROR');
        assert.deepEqual(
          emptyRes.body.error.details.map((d) => d.field).sort(),
          ['email', 'password'],
        );

        const whitespacePassword = '          ';
        const invalidPayloads = [
          { email: 'alice@example.com' },
          { password: 'ValidPassword123!' },
          { email: '', password: '' },
          { email: '   ', password: whitespacePassword },
          { email: 12345, password: 'ValidPassword123!' },
          { email: 'alice@example.com', password: 12345 },
          { email: null, password: null },
          { email: ['alice@example.com'], password: ['ValidPassword123!'] },
          { email: { $ne: '' }, password: { $gt: '' } },
          ['alice@example.com', 'ValidPassword123!'],
          { email: 'plainaddress', password: 'ValidPassword123!' },
          { email: 'user@localhost', password: 'ValidPassword123!' },
          { email: 'user..name@example.com', password: 'ValidPassword123!' },
          { email: 'alice@example.com', password: 'Pass\0word123!' },
        ];

        for (const payload of invalidPayloads) {
          const res = await request(app).post('/api/auth/login').send(payload).expect(400);
          assert.equal(res.body.success, false);
          assert.equal(res.body.error.code, 'VALIDATION_ERROR');
          assert.equal(res.headers['set-cookie'], undefined);
        }

        assert.equal(JSON.stringify(logger.entries).includes(whitespacePassword), false);

        const malformedJsonRes = await request(app)
          .post('/api/auth/login')
          .set('Content-Type', 'application/json')
          .send('{"email":"alice@example.com",')
          .expect(400);
        assert.equal(malformedJsonRes.body.error.code, 'INVALID_JSON');

        const oversizedRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: 'ValidPassword123!',
            padding: 'x'.repeat(110 * 1024),
          })
          .expect(413);
        assert.equal(oversizedRes.body.error.code, 'PAYLOAD_TOO_LARGE');

        await assert.rejects(
          () => loginUser({ email: null, password: 'ValidPassword123!' }, env),
          (err) => err instanceof ApiError && err.statusCode === 400 && err.code === 'VALIDATION_ERROR',
        );
        await assert.rejects(
          () => loginUser({ email: 'alice@example.com', password: '   ' }, env),
          (err) => err instanceof ApiError && err.statusCode === 400 && err.code === 'VALIDATION_ERROR',
        );

        assert.equal(dbCalled, false);
      },
    );
  });

  it('6. rejects unexpected body properties, NoSQL operator keys, prototype pollution keys, and query params', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    let dbCalled = false;

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        const extraFieldsRes = await request(app)
          .post('/api/auth/login')
          .send({
            name: 'Alice',
            email: 'alice@example.com',
            password: 'ValidPassword123!',
            role: 'admin',
            rememberMe: true,
          })
          .expect(400);

        assert.equal(extraFieldsRes.body.error.code, 'VALIDATION_ERROR');
        assert.deepEqual(
          extraFieldsRes.body.error.details.map((d) => d.field).sort(),
          ['name', 'rememberMe', 'role'],
        );

        const operatorRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: 'ValidPassword123!',
            $where: '1 == 1',
          })
          .expect(400);
        assert.equal(operatorRes.body.error.code, 'VALIDATION_ERROR');

        const dottedRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: 'ValidPassword123!',
            'user.role': 'admin',
          })
          .expect(400);
        assert.equal(dottedRes.body.error.code, 'VALIDATION_ERROR');

        const protoRes = await request(app)
          .post('/api/auth/login')
          .set('Content-Type', 'application/json')
          .send('{"email":"alice@example.com","password":"ValidPassword123!","__proto__":{"isAdmin":true}}')
          .expect(400);
        assert.equal(protoRes.body.error.code, 'VALIDATION_ERROR');
        assert.equal(({}).isAdmin, undefined);

        const queryRes = await request(app)
          .post('/api/auth/login?admin=true')
          .send({
            email: 'alice@example.com',
            password: 'ValidPassword123!',
          })
          .expect(400);
        assert.equal(queryRes.body.error.code, 'VALIDATION_ERROR');

        const directOperatorErrors = validateLoginBody({
          email: 'alice@example.com',
          password: 'ValidPassword123!',
          $ne: '',
        });
        assert.ok(directOperatorErrors.length > 0);

        assert.equal(dbCalled, false);
      },
    );
  });

  it('7. explicitly selects hidden +password field during login and fails closed if select() is unavailable', async () => {
    const env = createTestEnv();
    const plaintextPassword = 'ValidPassword123!';
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: plaintextPassword,
    });

    const selectCalls = [];
    const mockUserDoc = User.hydrate(storedUser);

    const mockUserModel = {
      findOne(filter) {
        assert.deepEqual(filter, { email: 'alice@example.com' });
        return {
          async select(projection) {
            selectCalls.push(projection);
            return mockUserDoc;
          },
        };
      },
    };

    const result = await loginUser(
      { email: 'ALICE@Example.COM', password: plaintextPassword },
      env,
      { UserModel: mockUserModel },
    );
    assert.deepEqual(selectCalls, ['+password']);
    assert.equal(result.user.id, String(storedUser._id));

    // Also verify query object without .select() fails closed rather than proceeding without +password
    const unsafeUserModel = {
      findOne() {
        return Promise.resolve(mockUserDoc);
      },
    };
    await assert.rejects(
      () =>
        loginUser(
          { email: 'alice@example.com', password: plaintextPassword },
          env,
          { UserModel: unsafeUserModel },
        ),
      /select\("\+password"\)/,
    );
  });

  it('8. respects production/environment cookie options (secure, sameSite, maxAge) and verifies JWT helper security', async () => {
    const plaintextPassword = 'ValidPassword123!';
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: plaintextPassword,
    });

    const prodEnv = createTestEnv({
      NODE_ENV: 'production',
      JWT_SECRET: '9fK!mP2xQ7#vL4wZ8@nR6tB3yD5hJ1cN',
      COOKIE_SECURE: 'true',
      COOKIE_SAME_SITE: 'none',
      COOKIE_MAX_AGE_MS: '3600000',
    });
    const prodApp = createApp({ env: prodEnv, logger: createSpyLogger() });

    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        const res = await request(prodApp)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: plaintextPassword,
          })
          .expect(200);

        const parsedCookie = parseSetCookieHeader(res.headers['set-cookie'], AUTH_COOKIE_NAME);
        assert.equal(parsedCookie.attrs.httponly, true);
        assert.equal(parsedCookie.attrs.secure, true);
        assert.equal(parsedCookie.attrs.samesite, 'None');
        assert.equal(parsedCookie.attrs['max-age'], '3600');
        assert.equal(parsedCookie.attrs.path, '/');

        const claims = verifyAuthToken(parsedCookie.value, prodEnv.jwtSecret);
        assert.equal(claims.sub, String(storedUser._id));
        assert.equal(claims.exp - claims.iat, 3600);
      },
    );

    // Direct JWT verification edge cases: tampering, wrong secret, alg=none, expiration
    const nowMs = 1_700_000_000_000;
    const token = signAuthToken({
      subject: 'user-123',
      jwtSecret: prodEnv.jwtSecret,
      expiresInMs: 120_000,
      nowMs,
    });
    const [headerB64, payloadB64, sigB64] = token.split('.');
    const tamperedPayload = Buffer.from(
      JSON.stringify({ sub: 'admin-999', iat: Math.floor(nowMs / 1000), exp: Math.floor(nowMs / 1000) + 120 }),
      'utf8',
    ).toString('base64url');
    assert.throws(
      () => verifyAuthToken(`${headerB64}.${tamperedPayload}.${sigB64}`, prodEnv.jwtSecret, { nowMs }),
      /Invalid JWT signature/,
    );
    assert.throws(
      () => verifyAuthToken(token, 'different_secret_key_123456', { nowMs }),
      /Invalid JWT signature/,
    );
    const noneHeader = Buffer.from(JSON.stringify({ alg: 'none', typ: 'JWT' }), 'utf8').toString('base64url');
    assert.throws(
      () => verifyAuthToken(`${noneHeader}.${payloadB64}.`, prodEnv.jwtSecret, { nowMs }),
      /Unsupported JWT header/,
    );
    assert.throws(
      () => verifyAuthToken(token, prodEnv.jwtSecret, { nowMs: nowMs + 120_000 }),
      /expired/,
    );

    // Reject weak/empty/whitespace JWT secrets, extra header fields, non-canonical base64url,
    // invalid temporal claims, NaN timestamps, and oversized tokens
    assert.throws(
      () => signAuthToken({ subject: 'user-123', jwtSecret: 'too_short', expiresInMs: 60_000 }),
      /at least 16 characters/,
    );
    assert.throws(
      () => signAuthToken({ subject: 'user-123', jwtSecret: 'has whitespace secret', expiresInMs: 60_000 }),
      /non-whitespace/,
    );
    assert.throws(() => verifyAuthToken(token, 'too_short', { nowMs }), /at least 16 characters/);
    assert.throws(() => verifyAuthToken(token, prodEnv.jwtSecret, { nowMs: Number.NaN }), /timestamp/);
    assert.throws(() => verifyAuthToken(`${'a'.repeat(8193)}`, prodEnv.jwtSecret, { nowMs }), /maximum allowed length/);

    const extraHeader = Buffer.from(
      JSON.stringify({ alg: 'HS256', typ: 'JWT', kid: 'injected' }),
      'utf8',
    ).toString('base64url');
    assert.throws(
      () => verifyAuthToken(`${extraHeader}.${payloadB64}.${sigB64}`, prodEnv.jwtSecret, { nowMs }),
      /Unsupported JWT header/,
    );

    const lastChar = sigB64.at(-1);
    const altChar = lastChar === 'A' ? 'B' : 'A';
    assert.throws(
      () => verifyAuthToken(`${headerB64}.${payloadB64}.${sigB64.slice(0, -1)}${altChar}`, prodEnv.jwtSecret, { nowMs }),
      /Non-canonical JWT signature|Invalid JWT signature/,
    );

    const floatExpPayload = Buffer.from(
      JSON.stringify({ sub: 'user-123', iat: 100, exp: 200.5 }),
      'utf8',
    ).toString('base64url');
    const floatExpSig = crypto
      .createHmac('sha256', prodEnv.jwtSecret)
      .update(`${headerB64}.${floatExpPayload}`)
      .digest('base64url');
    assert.throws(
      () => verifyAuthToken(`${headerB64}.${floatExpPayload}.${floatExpSig}`, prodEnv.jwtSecret, { nowMs }),
      /temporal claims are invalid/,
    );

    const missingExpPayload = Buffer.from(
      JSON.stringify({ sub: 'user-123', iat: Math.floor(nowMs / 1000) }),
      'utf8',
    ).toString('base64url');
    const missingExpSig = crypto
      .createHmac('sha256', prodEnv.jwtSecret)
      .update(`${headerB64}.${missingExpPayload}`)
      .digest('base64url');
    assert.throws(
      () => verifyAuthToken(`${headerB64}.${missingExpPayload}.${missingExpSig}`, prodEnv.jwtSecret, { nowMs }),
      /temporal claims are invalid/,
    );

    // Reject future `iat` and invalid/future optional `nbf` claims
    const nowSec = Math.floor(nowMs / 1000);
    const signCustomPayload = (customPayload) => {
      const encoded = Buffer.from(JSON.stringify(customPayload), 'utf8').toString('base64url');
      const sig = crypto
        .createHmac('sha256', prodEnv.jwtSecret)
        .update(`${headerB64}.${encoded}`)
        .digest('base64url');
      return `${headerB64}.${encoded}.${sig}`;
    };

    assert.throws(
      () =>
        verifyAuthToken(
          signCustomPayload({ sub: 'user-123', iat: nowSec + 10, exp: nowSec + 120 }),
          prodEnv.jwtSecret,
          { nowMs },
        ),
      /future/,
    );
    assert.throws(
      () =>
        verifyAuthToken(
          signCustomPayload({ sub: 'user-123', iat: nowSec, nbf: -1, exp: nowSec + 120 }),
          prodEnv.jwtSecret,
          { nowMs },
        ),
      /not-before claim is invalid/,
    );
    assert.throws(
      () =>
        verifyAuthToken(
          signCustomPayload({ sub: 'user-123', iat: nowSec, nbf: 'invalid', exp: nowSec + 120 }),
          prodEnv.jwtSecret,
          { nowMs },
        ),
      /not-before claim is invalid/,
    );
    assert.throws(
      () =>
        verifyAuthToken(
          signCustomPayload({ sub: 'user-123', iat: nowSec, nbf: nowSec + 120, exp: nowSec + 120 }),
          prodEnv.jwtSecret,
          { nowMs },
        ),
      /not-before claim is invalid/,
    );
    assert.throws(
      () =>
        verifyAuthToken(
          signCustomPayload({ sub: 'user-123', iat: nowSec, nbf: nowSec + 30, exp: nowSec + 120 }),
          prodEnv.jwtSecret,
          { nowMs },
        ),
      /not yet valid/,
    );

    // Rounding boundary consistency: non-multiple-of-1000 maxAgeMs floors identically in cookie Max-Age and JWT exp-iat
    const boundaryEnv = createTestEnv({ COOKIE_MAX_AGE_MS: '60999' });
    const boundaryApp = createApp({ env: boundaryEnv, logger: createSpyLogger() });
    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        const boundaryRes = await request(boundaryApp)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: plaintextPassword })
          .expect(200);
        const boundaryCookie = parseSetCookieHeader(boundaryRes.headers['set-cookie'], AUTH_COOKIE_NAME);
        assert.equal(boundaryCookie.attrs['max-age'], '60');
        const boundaryClaims = verifyAuthToken(boundaryCookie.value, boundaryEnv.jwtSecret);
        assert.equal(boundaryClaims.exp - boundaryClaims.iat, 60);
      },
    );

    // Malformed cookie environment fails closed in buildAuthCookieOptions
    assert.throws(() => buildAuthCookieOptions(null), /missing/);
    assert.throws(
      () => buildAuthCookieOptions({ isProduction: false, cookie: { sameSite: 'none', secure: false, maxAgeMs: 60000 } }),
      /secure must be true/,
    );
    assert.throws(
      () => buildAuthCookieOptions({ isProduction: false, cookie: { sameSite: 'invalid', secure: false, maxAgeMs: 60000 } }),
      /sameSite/,
    );
    assert.throws(
      () => buildAuthCookieOptions({ isProduction: false, cookie: { sameSite: 'lax', secure: false, maxAgeMs: 100 } }),
      /maxAgeMs/,
    );
  });

  it('9. never leaks JWT, password, password hash, or secret into JSON response or logs', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv({ JWT_SECRET: 'super_unique_test_jwt_secret_987654' });
    const app = createApp({ env, logger });
    const plaintextPassword = 'SuperSecretLoginPass99!';
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: plaintextPassword,
    });

    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: plaintextPassword,
          })
          .expect(200);

        const parsedCookie = parseSetCookieHeader(res.headers['set-cookie'], AUTH_COOKIE_NAME);
        const signedJwt = parsedCookie.value;

        const serializedBody = JSON.stringify(res.body);
        const serializedLogs = JSON.stringify(logger.entries);

        assert.equal(res.body.data.token, undefined);
        assert.equal(res.body.data.accessToken, undefined);
        assert.equal(res.body.data.refreshToken, undefined);
        assert.equal(res.body.data.jwt, undefined);
        assert.equal(Object.hasOwn(res.body.data.user, 'password'), false);
        assert.equal(Object.hasOwn(res.body.data.user, '_id'), false);
        assert.equal(Object.hasOwn(res.body.data.user, '__v'), false);

        assert.equal(serializedBody.includes(signedJwt), false);
        assert.equal(serializedBody.includes('eyJ'), false);
        assert.equal(serializedBody.includes('password'), false);
        assert.equal(serializedBody.includes(plaintextPassword), false);
        assert.equal(serializedBody.includes(storedUser.password), false);
        assert.equal(serializedBody.includes(env.jwtSecret), false);

        assert.equal(serializedLogs.includes(signedJwt), false);
        assert.equal(serializedLogs.includes(plaintextPassword), false);
        assert.equal(serializedLogs.includes(storedUser.password), false);
        assert.equal(serializedLogs.includes(env.jwtSecret), false);
      },
    );
  });

  it('10. enforces strict login rate limiting safely while keeping health and registration routes independent', async () => {
    const env = createTestEnv({ RATE_LIMIT_MAX_REQUESTS: '50', AUTH_RATE_LIMIT_MAX_REQUESTS: '2' });
    const app = createApp({
      env,
      logger: createSpyLogger(),
    });
    const storedUser = await createStoredUserRecord({
      email: 'alice@example.com',
      password: 'ValidPassword123!',
    });

    await withStubbedUserCollection(
      {
        findOne: async (filter) => (filter.email === storedUser.email ? { ...storedUser } : null),
        insertOne: async (doc) => ({ acknowledged: true, insertedId: doc._id }),
      },
      async () => {
        await request(app)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: 'WrongPassword1!' })
          .expect(401);

        await request(app)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: 'ValidPassword123!' })
          .expect(200);

        const limited = await request(app)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: 'ValidPassword123!' })
          .expect(429);

        assert.equal(limited.body.success, false);
        assert.equal(limited.body.error.code, 'RATE_LIMIT_EXCEEDED');
        assert.equal(
          limited.body.error.message,
          'Rate limit exceeded for sensitive operation. Please try again later.',
        );
        assert.equal(limited.body.error.stack, undefined);
        assert.equal(limited.headers['set-cookie'], undefined);

        // Existing health and registration routes remain unaffected by login-specific rate limit hits
        const health = await request(app).get('/api/health').expect(200);
        assert.equal(health.body.success, true);

        const reg = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'New User',
            email: 'newuser@example.com',
            password: 'ValidPassword123!',
          })
          .expect(201);
        assert.equal(reg.body.success, true);
      },
    );

    const customLoginLimiter = createStrictRateLimiter(env, { windowMs: 60000, max: 1 });
    const appWithOverride = createApp({
      env,
      logger: createSpyLogger(),
      authDeps: { loginRateLimiter: customLoginLimiter },
    });

    await withStubbedUserCollection(
      {
        findOne: async () => ({ ...storedUser }),
      },
      async () => {
        await request(appWithOverride)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: 'ValidPassword123!' })
          .expect(200);

        await request(appWithOverride)
          .post('/api/auth/login')
          .send({ email: 'alice@example.com', password: 'ValidPassword123!' })
          .expect(429);
      },
    );
  });

  it('11. handles unexpected database failures safely without leaking credentials or stack traces', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const secretUri = 'mongodb+srv://svc:SuperSecretDbPass@cluster0.mongodb.net/skin_lesion_agent';
    const userPassword = 'UserPlaintextSecret1!';

    await withStubbedUserCollection(
      {
        findOne: async () => {
          const dbError = new Error(`Topology closed for ${secretUri}`);
          dbError.name = 'MongoNetworkError';
          dbError.stack = `MongoNetworkError: ${secretUri}\n    at Server.select`;
          throw dbError;
        },
      },
      async () => {
        const res = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: userPassword,
          })
          .expect(500);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'INTERNAL_ERROR');
        assert.equal(res.body.error.message, 'An unexpected internal server error occurred.');
        assert.equal(res.body.error.stack, undefined);
        assert.equal(res.headers['set-cookie'], undefined);
        assert.equal(JSON.stringify(res.body).includes('SuperSecretDbPass'), false);
        assert.equal(JSON.stringify(res.body).includes('MongoNetworkError'), false);
        assert.equal(JSON.stringify(res.body).includes(userPassword), false);
        assert.equal(JSON.stringify(logger.entries).includes('SuperSecretDbPass'), false);
        assert.equal(JSON.stringify(logger.entries).includes(userPassword), false);
      },
    );
  });

  it('12. fails closed with 500 on malformed database user records and never issues tokens or cookies', async () => {
    const env = createTestEnv();
    const validPassword = 'ValidPassword123!';
    const validHash = await bcrypt.hash(validPassword, BCRYPT_SALT_ROUNDS);

    const malformedModels = [
      // Plain object missing comparePassword()
      {
        findOne: () => ({
          select: async () => ({
            _id: '507f1f77bcf86cd799439011',
            name: 'Alice',
            email: 'alice@example.com',
            password: validHash,
          }),
        }),
      },
      // Missing _id
      {
        findOne: () => ({
          select: async () => ({
            name: 'Alice',
            email: 'alice@example.com',
            password: validHash,
            comparePassword: async () => true,
          }),
        }),
      },
      // Non-ObjectId plain object _id
      {
        findOne: () => ({
          select: async () => ({
            _id: {},
            name: 'Alice',
            email: 'alice@example.com',
            password: validHash,
            comparePassword: async () => true,
          }),
        }),
      },
      // Missing password hash even after .select('+password')
      {
        findOne: () => ({
          select: async () => ({
            _id: '507f1f77bcf86cd799439011',
            name: 'Alice',
            email: 'alice@example.com',
            comparePassword: async () => true,
          }),
        }),
      },
      // Non-object / array record
      {
        findOne: () => ({
          select: async () => ['not-a-user'],
        }),
      },
      // comparePassword returns non-boolean truthy value
      {
        findOne: () => ({
          select: async () => ({
            _id: '507f1f77bcf86cd799439011',
            name: 'Alice',
            email: 'alice@example.com',
            password: validHash,
            comparePassword: async () => 'true',
          }),
        }),
      },
    ];

    for (const malformedModel of malformedModels) {
      const app = createApp({
        env,
        logger: createSpyLogger(),
        authDeps: { UserModel: malformedModel },
      });

      const res = await request(app)
        .post('/api/auth/login')
        .send({
          email: 'alice@example.com',
          password: validPassword,
        })
        .expect(500);

      assert.equal(res.body.success, false);
      assert.equal(res.body.error.code, 'INTERNAL_ERROR');
      assert.equal(res.body.error.message, 'An unexpected internal server error occurred.');
      assert.equal(res.headers['set-cookie'], undefined);
      assert.equal(res.body.data, undefined);
    }

    // Also verify raw DB record lacking password hash via User.collection.findOne fails closed
    const appRealModel = createApp({ env, logger: createSpyLogger() });
    await withStubbedUserCollection(
      {
        findOne: async () => ({
          _id: new mongoose.Types.ObjectId(),
          name: 'Alice',
          email: 'alice@example.com',
        }),
      },
      async () => {
        const res = await request(appRealModel)
          .post('/api/auth/login')
          .send({
            email: 'alice@example.com',
            password: validPassword,
          })
          .expect(500);

        assert.equal(res.body.error.code, 'INTERNAL_ERROR');
        assert.equal(res.headers['set-cookie'], undefined);
      },
    );
  });

  it('13. preserves registration and health endpoint regression behavior alongside login', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const storedUsers = new Map();

    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          const found = storedUsers.get(filter.email);
          return found ? { ...found } : null;
        },
        insertOne: async (doc) => {
          storedUsers.set(doc.email, { ...doc });
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        const regRes = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Dr. Bob Lee',
            email: 'Bob.Lee@Example.COM',
            password: 'StrongPassword123!',
          })
          .expect(201);

        assert.equal(regRes.body.success, true);
        assert.equal(regRes.headers['set-cookie'], undefined);
        assert.equal(regRes.body.data.user.email, 'bob.lee@example.com');

        const loginRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'bob.lee@example.com',
            password: 'StrongPassword123!',
          })
          .expect(200);

        assert.equal(loginRes.body.success, true);
        assert.equal(loginRes.body.data.user.id, regRes.body.data.user.id);
        assert.equal(loginRes.body.data.user.email, 'bob.lee@example.com');
        const cookie = parseSetCookieHeader(loginRes.headers['set-cookie'], AUTH_COOKIE_NAME);
        assert.equal(verifyAuthToken(cookie.value, env.jwtSecret).sub, regRes.body.data.user.id);

        const healthRes = await request(app).get('/api/health').expect(200);
        assert.equal(healthRes.body.success, true);
        assert.equal(healthRes.body.data.service, 'backend');

        const liveRes = await request(app).get('/api/health/live').expect(200);
        assert.equal(liveRes.body.data.status, 'ok');
      },
    );
  });
});
