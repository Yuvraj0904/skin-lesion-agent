import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import http from 'node:http';
import { describe, it } from 'node:test';
import bcrypt from 'bcryptjs';
import cookieParser from 'cookie-parser';
import express from 'express';
import mongoose from 'mongoose';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import { AUTH_COOKIE_NAME } from '../src/constants/security.js';
import { createAuthenticate } from '../src/middleware/authenticate.js';
import { createErrorHandler } from '../src/middleware/errorHandler.js';
import { BCRYPT_SALT_ROUNDS, User } from '../src/models/user.model.js';
import { buildPublicUserPayload } from '../src/services/auth.service.js';
import { signAuthToken } from '../src/utils/jwt.js';

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5057',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'debug',
    AUTH_RATE_LIMIT_MAX_REQUESTS: '20',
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

function signCustomJwt(payloadObj, jwtSecret, headerObj = { alg: 'HS256', typ: 'JWT' }) {
  const encodedHeader = Buffer.from(JSON.stringify(headerObj), 'utf8').toString('base64url');
  const encodedPayload = Buffer.from(JSON.stringify(payloadObj), 'utf8').toString('base64url');
  const signingInput = `${encodedHeader}.${encodedPayload}`;
  const signature = crypto
    .createHmac('sha256', jwtSecret)
    .update(signingInput)
    .digest('base64url');
  return `${signingInput}.${signature}`;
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
    role: 'admin',
    internalFlag: 'should_not_leak',
    __v: 0,
    createdAt: now,
    updatedAt: now,
  };
}

describe('Authentication Middleware & Protected Route (Phase 2.5)', () => {
  it('1. rejects missing, empty, whitespace-only, and wrong-name cookies with generic 401 before DB lookup', async () => {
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
        const missingRes = await request(app).get('/api/auth/me').expect(401);
        const emptyRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=`)
          .expect(401);
        const whitespaceRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=%20%20%20`)
          .expect(401);
        const wrongCookieRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', 'token=some-value')
          .expect(401);

        for (const res of [missingRes, emptyRes, whitespaceRes, wrongCookieRes]) {
          assert.equal(res.body.success, false);
          assert.equal(res.body.error.code, 'UNAUTHORIZED');
          assert.equal(res.body.error.message, 'Authentication required. Please sign in to continue.');
          assert.equal(res.body.error.stack, undefined);
          assert.equal(res.body.data, undefined);
        }

        assert.equal(dbCalled, false);
      },
    );
  });

  it('2. rejects malformed, tampered, alg=none, and expired JWTs with generic 401 before DB lookup', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const userId = new mongoose.Types.ObjectId().toString();
    let dbCalled = false;

    const validToken = signAuthToken({
      subject: userId,
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    });
    const [headerB64, payloadB64, sigB64] = validToken.split('.');
    const tamperedToken = `${headerB64}.${Buffer.from(
      JSON.stringify({
        sub: userId,
        role: 'admin',
        isAdmin: true,
        iat: Math.floor(Date.now() / 1000),
        exp: Math.floor(Date.now() / 1000) + 3600,
      }),
      'utf8',
    ).toString('base64url')}.${sigB64}`;

    const noneAlgToken = `${Buffer.from(
      JSON.stringify({ alg: 'none', typ: 'JWT' }),
      'utf8',
    ).toString('base64url')}.${payloadB64}.`;

    const nowSeconds = Math.floor(Date.now() / 1000);
    const expiredToken = signCustomJwt(
      { sub: userId, iat: nowSeconds - 300, exp: nowSeconds - 10 },
      env.jwtSecret,
    );

    const badTokens = [
      'not-a-jwt',
      'a.b',
      'a.b.c.d',
      '!!!.@@@.###',
      tamperedToken,
      noneAlgToken,
      expiredToken,
      signAuthToken({
        subject: userId,
        jwtSecret: 'different_secret_key_987654321',
        expiresInMs: 60_000,
      }),
    ];

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        for (const badToken of badTokens) {
          const res = await request(app)
            .get('/api/auth/me')
            .set('Cookie', `${AUTH_COOKIE_NAME}=${badToken}`)
            .expect(401);

          assert.equal(res.body.success, false);
          assert.equal(res.body.error.code, 'UNAUTHORIZED');
          assert.equal(res.body.error.message, 'Authentication required. Please sign in to continue.');
          assert.equal(JSON.stringify(res.body).includes('expired'), false);
          assert.equal(JSON.stringify(res.body).includes('signature'), false);
        }

        assert.equal(dbCalled, false);
      },
    );
  });

  it('3. rejects invalid JWT subjects and malformed ObjectIds (including 12-char Mongoose bypass strings) before DB lookup', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const nowSeconds = Math.floor(Date.now() / 1000);
    let dbCalled = false;

    const invalidSubjectTokens = [
      signCustomJwt({ iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt({ sub: '', iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt({ sub: '   ', iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt({ sub: 12345, iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt({ sub: 'not-an-object-id', iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      // 12-char ASCII strings pass mongoose.Types.ObjectId.isValid() alone; regex must block them
      signCustomJwt({ sub: '123456789012', iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt({ sub: 'zzzzzzzzzzzzzzzzzzzzzzzz', iat: nowSeconds, exp: nowSeconds + 600 }, env.jwtSecret),
      signCustomJwt(
        { sub: ` ${new mongoose.Types.ObjectId().toString()} `, iat: nowSeconds, exp: nowSeconds + 600 },
        env.jwtSecret,
      ),
    ];

    await withStubbedUserCollection(
      {
        findOne: async () => {
          dbCalled = true;
          return null;
        },
      },
      async () => {
        for (const token of invalidSubjectTokens) {
          const res = await request(app)
            .get('/api/auth/me')
            .set('Cookie', `${AUTH_COOKIE_NAME}=${token}`)
            .expect(401);

          assert.equal(res.body.error.code, 'UNAUTHORIZED');
          assert.equal(res.body.error.message, 'Authentication required. Please sign in to continue.');
        }

        assert.equal(dbCalled, false);
      },
    );
  });

  it('4. rejects deleted or nonexistent users with the exact same generic 401 response', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const deletedUserId = new mongoose.Types.ObjectId();
    const token = signAuthToken({
      subject: String(deletedUserId),
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    });

    const missingCookieRes = await request(app).get('/api/auth/me').expect(401);
    let queriedFilter = null;

    let deletedUserRes;
    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          queriedFilter = filter;
          return null;
        },
      },
      async () => {
        deletedUserRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=${token}`)
          .expect(401);
      },
    );

    assert.equal(String(queriedFilter._id), String(deletedUserId));
    assert.equal(deletedUserRes.status, missingCookieRes.status);
    assert.equal(deletedUserRes.body.error.code, missingCookieRes.body.error.code);
    assert.equal(deletedUserRes.body.error.message, missingCookieRes.body.error.message);
    assert.equal(deletedUserRes.body.data, undefined);
  });

  it('5. authenticates valid JWT cookie, selects only safe projection fields, freezes req.user, and omits password/secrets', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv({ JWT_SECRET: 'super_unique_auth_middleware_secret_123' });
    const storedUser = await createStoredUserRecord({
      name: 'Dr. Alice Smith',
      email: 'alice.smith@example.com',
      password: 'StrongPassword123!',
    });

    const validToken = signAuthToken({
      subject: String(storedUser._id),
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    });

    // Verify direct middleware execution on an isolated protected route and req.user immutability
    const isolatedApp = express();
    isolatedApp.use(cookieParser());
    let capturedReqUser = null;
    const authenticate = createAuthenticate(env);
    isolatedApp.get('/isolated-protected', authenticate, (req, res) => {
      capturedReqUser = req.user;
      res.status(200).json({ ok: true, user: req.user });
    });
    isolatedApp.use(createErrorHandler(logger));

    const recordedProjections = [];
    await withStubbedUserCollection(
      {
        findOne: async (filter, options) => {
          recordedProjections.push({ filter, projection: options?.projection });
          // Return full record including password/role/__v to verify middleware strips everything unsafe
          return { ...storedUser };
        },
      },
      async () => {
        const isolatedRes = await request(isolatedApp)
          .get('/isolated-protected')
          .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
          .expect(200);

        assert.equal(isolatedRes.body.ok, true);
        assert.ok(Object.isFrozen(capturedReqUser));
        assert.deepEqual(Object.keys(capturedReqUser).sort(), [
          'createdAt',
          'email',
          'id',
          'name',
          'updatedAt',
        ]);
        assert.equal(capturedReqUser.id, String(storedUser._id));
        assert.equal(Object.hasOwn(capturedReqUser, 'password'), false);
        assert.equal(Object.hasOwn(capturedReqUser, 'role'), false);
        assert.equal(Object.hasOwn(capturedReqUser, '_id'), false);
        assert.equal(Object.hasOwn(capturedReqUser, '__v'), false);
        assert.deepEqual(recordedProjections[0].projection, {
          name: 1,
          email: 1,
          createdAt: 1,
          updatedAt: 1,
        });

        // Also test via createApp() protected /api/auth/me route
        const app = createApp({ env, logger });
        const meRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
          .expect(200);

        assert.equal(meRes.body.success, true);
        assert.equal(meRes.body.message, 'Authenticated user retrieved successfully.');
        assert.deepEqual(Object.keys(meRes.body.data), ['user']);
        assert.deepEqual(Object.keys(meRes.body.data.user).sort(), [
          'createdAt',
          'email',
          'id',
          'name',
          'updatedAt',
        ]);
        assert.equal(meRes.body.data.user.id, String(storedUser._id));
        assert.equal(meRes.body.data.user.name, 'Dr. Alice Smith');
        assert.equal(meRes.body.data.user.email, 'alice.smith@example.com');
        assert.equal(meRes.body.data.user.createdAt, storedUser.createdAt.toISOString());
        assert.equal(meRes.body.data.user.updatedAt, storedUser.updatedAt.toISOString());

        const serializedBody = JSON.stringify(meRes.body);
        const serializedLogs = JSON.stringify(logger.entries);
        assert.equal(serializedBody.includes('password'), false);
        assert.equal(serializedBody.includes(storedUser.password), false);
        assert.equal(serializedBody.includes(validToken), false);
        assert.equal(serializedBody.includes(env.jwtSecret), false);
        assert.equal(serializedBody.includes('should_not_leak'), false);
        assert.equal(serializedLogs.includes(validToken), false);
        assert.equal(serializedLogs.includes(storedUser.password), false);
        assert.equal(serializedLogs.includes(env.jwtSecret), false);
      },
    );
  });

  it('6. never trusts user IDs from headers/query/body and never attaches unverified token claims', async () => {
    const env = createTestEnv();
    const alice = await createStoredUserRecord({ name: 'Alice', email: 'alice@example.com' });
    const bob = await createStoredUserRecord({ name: 'Bob', email: 'bob@example.com' });

    const aliceTokenWithExtraClaims = signCustomJwt(
      {
        sub: String(alice._id),
        role: 'superadmin',
        isAdmin: true,
        iat: Math.floor(Date.now() / 1000),
        exp: Math.floor(Date.now() / 1000) + 3600,
      },
      env.jwtSecret,
    );

    const app = createApp({ env, logger: createSpyLogger() });
    const queriedIds = [];

    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          queriedIds.push(String(filter._id));
          if (String(filter._id) === String(alice._id)) {
            return { ...alice };
          }
          if (String(filter._id) === String(bob._id)) {
            return { ...bob };
          }
          return null;
        },
      },
      async () => {
        const res = await request(app)
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=${aliceTokenWithExtraClaims}`)
          .set('X-User-Id', String(bob._id))
          .send({ userId: String(bob._id), _id: String(bob._id) })
          .expect(200);

        assert.deepEqual(queriedIds, [String(alice._id)]);
        assert.equal(res.body.data.user.id, String(alice._id));
        assert.equal(res.body.data.user.role, undefined);
        assert.equal(res.body.data.user.isAdmin, undefined);

        // Query parameters on /api/auth/me are rejected before authentication / DB lookup
        const badQueryRes = await request(app)
          .get(`/api/auth/me?userId=${bob._id}`)
          .set('Cookie', `${AUTH_COOKIE_NAME}=${aliceTokenWithExtraClaims}`)
          .expect(400);
        assert.equal(badQueryRes.body.error.code, 'VALIDATION_ERROR');
        assert.deepEqual(queriedIds, [String(alice._id)]);
      },
    );
  });

  it('7. fails closed with 500 on DB failures, malformed DB user records, and missing JWT secret', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const userId = new mongoose.Types.ObjectId();
    const validToken = signAuthToken({
      subject: String(userId),
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    });

    const secretUri = 'mongodb+srv://svc:SuperSecretDbPass@cluster0.mongodb.net/skin_lesion_agent';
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
          .get('/api/auth/me')
          .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
          .expect(500);

        assert.equal(res.body.success, false);
        assert.equal(res.body.error.code, 'INTERNAL_ERROR');
        assert.equal(res.body.error.message, 'An unexpected internal server error occurred.');
        assert.equal(res.body.error.stack, undefined);
        assert.equal(JSON.stringify(res.body).includes('SuperSecretDbPass'), false);
        assert.equal(JSON.stringify(logger.entries).includes('SuperSecretDbPass'), false);
      },
    );

    // Malformed DB records fail closed
    const otherUserId = new mongoose.Types.ObjectId();
    const malformedModels = [
      { findById: () => ({ select: async () => ['not-an-object'] }) },
      { findById: () => ({ select: async () => ({ _id: otherUserId, name: 'Other', email: 'other@example.com' }) }) },
      { findById: () => ({ select: async () => ({ _id: userId, name: '', email: 'alice@example.com' }) }) },
      { findById: () => Promise.resolve({ _id: userId, name: 'Alice', email: 'alice@example.com' }) },
    ];

    for (const malformedModel of malformedModels) {
      const malformedApp = createApp({
        env,
        logger: createSpyLogger(),
        authDeps: { UserModel: malformedModel },
      });

      const res = await request(malformedApp)
        .get('/api/auth/me')
        .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
        .expect(500);

      assert.equal(res.body.error.code, 'INTERNAL_ERROR');
      assert.equal(res.body.data, undefined);
    }

    // Missing JWT secret in env never silently bypasses authentication
    const brokenApp = express();
    brokenApp.use(cookieParser());
    let nextCalledWithoutError = false;
    brokenApp.get(
      '/broken-protected',
      createAuthenticate({ jwtSecret: '' }),
      (_req, res) => {
        nextCalledWithoutError = true;
        res.status(200).json({ ok: true });
      },
    );
    brokenApp.use(createErrorHandler(createSpyLogger()));

    const missingSecretRes = await request(brokenApp).get('/broken-protected').expect(500);
    assert.equal(missingSecretRes.body.error.code, 'INTERNAL_ERROR');
    assert.equal(nextCalledWithoutError, false);

    // Malformed dependencies fail closed with 500 instead of returning 401
    for (const badDeps of [{ UserModel: {} }, { verifyToken: 'not-a-function' }]) {
      const badDepsApp = express();
      badDepsApp.use(cookieParser());
      badDepsApp.get('/bad-deps', createAuthenticate(env, badDeps), (_req, res) => {
        res.status(200).json({ ok: true });
      });
      badDepsApp.use(createErrorHandler(createSpyLogger()));

      const badDepsRes = await request(badDepsApp)
        .get('/bad-deps')
        .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
        .expect(500);
      assert.equal(badDepsRes.body.error.code, 'INTERNAL_ERROR');
    }
  });

  it('8. integrates end-to-end with login cookie while keeping register, login, and health routes public', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const storedUsers = new Map();

    await withStubbedUserCollection(
      {
        findOne: async (filter) => {
          if (filter.email) {
            const found = storedUsers.get(filter.email);
            return found ? { ...found } : null;
          }
          if (filter._id) {
            for (const doc of storedUsers.values()) {
              if (String(doc._id) === String(filter._id)) {
                return { ...doc };
              }
            }
          }
          return null;
        },
        insertOne: async (doc) => {
          storedUsers.set(doc.email, { ...doc });
          return { acknowledged: true, insertedId: doc._id };
        },
      },
      async () => {
        // Anonymous protected route rejected
        await request(app).get('/api/auth/me').expect(401);

        // Public registration remains accessible without cookie
        const regRes = await request(app)
          .post('/api/auth/register')
          .send({
            name: 'Dr. Carol King',
            email: 'Carol.King@Example.COM',
            password: 'StrongPassword123!',
          })
          .expect(201);
        assert.equal(regRes.body.success, true);

        // Public login remains accessible without cookie and issues AUTH_COOKIE_NAME cookie
        const loginRes = await request(app)
          .post('/api/auth/login')
          .send({
            email: 'carol.king@example.com',
            password: 'StrongPassword123!',
          })
          .expect(200);

        const setCookie = loginRes.headers['set-cookie'];
        assert.ok(Array.isArray(setCookie) && setCookie[0].startsWith(`${AUTH_COOKIE_NAME}=`));

        // Protected route succeeds with exact cookie issued by login
        const meRes = await request(app)
          .get('/api/auth/me')
          .set('Cookie', setCookie[0].split(';')[0])
          .expect(200);

        assert.equal(meRes.body.success, true);
        assert.equal(meRes.body.data.user.id, regRes.body.data.user.id);
        assert.equal(meRes.body.data.user.name, 'Dr. Carol King');
        assert.equal(meRes.body.data.user.email, 'carol.king@example.com');

        // Public health endpoints remain unaffected
        await request(app).get('/api/health').expect(200);
        await request(app).get('/api/health/live').expect(200);
      },
    );
  });

  it('9. validates buildPublicUserPayload and executes full real local HTTP lifecycle over TCP', async () => {
    // 1. Direct DTO validation across Mongoose document, lean object, and invalid inputs
    const now = new Date('2026-12-01T10:00:00.000Z');
    const mongooseUser = new User({
      name: 'Dr. Dana Fox',
      email: 'dana.fox@example.com',
      password: 'ValidPassword123!',
    });
    mongooseUser.createdAt = now;
    mongooseUser.updatedAt = now;

    const dtoFromDoc = buildPublicUserPayload(mongooseUser);
    assert.ok(Object.isFrozen(dtoFromDoc));
    assert.deepEqual(Object.keys(dtoFromDoc).sort(), [
      'createdAt',
      'email',
      'id',
      'name',
      'updatedAt',
    ]);
    assert.equal(dtoFromDoc.id, String(mongooseUser._id));
    assert.equal(Object.hasOwn(dtoFromDoc, 'password'), false);

    const leanObject = {
      _id: new mongoose.Types.ObjectId(),
      name: 'Lean User',
      email: 'lean@example.com',
      password: 'should-never-appear',
      __v: 3,
      createdAt: now,
      updatedAt: now,
    };
    const dtoFromLean = buildPublicUserPayload(leanObject);
    assert.equal(dtoFromLean.id, String(leanObject._id));
    assert.equal(Object.hasOwn(dtoFromLean, 'password'), false);
    assert.equal(Object.hasOwn(dtoFromLean, '__v'), false);

    for (const invalidRecord of [
      null,
      [],
      { _id: {}, name: 'Alice', email: 'alice@example.com' },
      { _id: '507f1f77bcf86cd799439011', name: '', email: 'alice@example.com' },
      { _id: '507f1f77bcf86cd799439011', name: 'Alice', email: '' },
    ]) {
      assert.throws(() => buildPublicUserPayload(invalidRecord), /malformed user record/);
    }

    // 2. Real local HTTP server lifecycle: register -> login -> cookie -> /api/auth/me -> negative cookies
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });
    const storedUsers = new Map();
    const server = http.createServer(app);

    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const address = server.address();
    const baseUrl = `http://127.0.0.1:${address.port}`;

    try {
      await withStubbedUserCollection(
        {
          findOne: async (filter) => {
            if (filter.email) {
              const found = storedUsers.get(filter.email);
              return found ? { ...found } : null;
            }
            if (filter._id) {
              for (const doc of storedUsers.values()) {
                if (String(doc._id) === String(filter._id)) {
                  return { ...doc };
                }
              }
            }
            return null;
          },
          insertOne: async (doc) => {
            storedUsers.set(doc.email, { ...doc });
            return { acknowledged: true, insertedId: doc._id };
          },
        },
        async () => {
          const registerResponse = await fetch(`${baseUrl}/api/auth/register`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              name: 'Dr. Evan Moss',
              email: 'Evan.Moss@Example.COM',
              password: 'StrongPassword123!',
            }),
          });
          assert.equal(registerResponse.status, 201);
          const registerBody = await registerResponse.json();

          const loginResponse = await fetch(`${baseUrl}/api/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              email: 'evan.moss@example.com',
              password: 'StrongPassword123!',
            }),
          });
          assert.equal(loginResponse.status, 200);
          const loginBody = await loginResponse.json();
          const setCookieHeader = loginResponse.headers.get('set-cookie');
          assert.ok(setCookieHeader && setCookieHeader.includes(`${AUTH_COOKIE_NAME}=`));
          assert.ok(setCookieHeader.includes('HttpOnly'));
          const cookiePair = setCookieHeader.split(';')[0];

          const meResponse = await fetch(`${baseUrl}/api/auth/me`, {
            headers: { Cookie: cookiePair },
          });
          assert.equal(meResponse.status, 200);
          const meBody = await meResponse.json();
          assert.deepEqual(meBody.data.user, loginBody.data.user);
          assert.equal(meBody.data.user.id, registerBody.data.user.id);

          // Negative cases over real HTTP
          const nowSec = Math.floor(Date.now() / 1000);
          const expiredJwt = signCustomJwt(
            { sub: meBody.data.user.id, iat: nowSec - 120, exp: nowSec - 5 },
            env.jwtSecret,
          );
          const rawJwt = cookiePair.slice(cookiePair.indexOf('=') + 1);
          const [h, p, s] = rawJwt.split('.');
          const tamperedJwt = `${h}.${p}.${s.slice(0, -1)}${s.endsWith('a') ? 'b' : 'a'}`;

          for (const headers of [
            {},
            { Cookie: `${AUTH_COOKIE_NAME}=${expiredJwt}` },
            { Cookie: `${AUTH_COOKIE_NAME}=${tamperedJwt}` },
            { Cookie: `${AUTH_COOKIE_NAME}=invalid.token` },
          ]) {
            const rejected = await fetch(`${baseUrl}/api/auth/me`, { headers });
            assert.equal(rejected.status, 401);
            const rejectedBody = await rejected.json();
            assert.equal(rejectedBody.error.code, 'UNAUTHORIZED');
          }
        },
      );
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
