import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import http from 'node:http';
import { describe, it } from 'node:test';
import mongoose from 'mongoose';
import request from 'supertest';
import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import {
  AUTH_COOKIE_NAME,
  buildAuthCookieOptions,
  buildClearAuthCookieOptions,
} from '../src/constants/security.js';
import { createGeneralRateLimiter } from '../src/middleware/rateLimiter.js';
import { User } from '../src/models/user.model.js';
import { signAuthToken } from '../src/utils/jwt.js';

function createTestEnv(overrides = {}) {
  return loadEnv({
    NODE_ENV: 'test',
    PORT: '5058',
    MONGODB_URI: 'mongodb://localhost:27017/skin_lesion_agent_test',
    JWT_SECRET: 'local_dev_test_key_987654321',
    FRONTEND_URL: 'http://localhost:5173',
    AGENT_SERVICE_URL: 'http://localhost:8000',
    LOG_LEVEL: 'debug',
    RATE_LIMIT_MAX_REQUESTS: '50',
    AUTH_RATE_LIMIT_MAX_REQUESTS: '3',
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

function signCustomJwt(payloadObj, jwtSecret) {
  const encodedHeader = Buffer.from(JSON.stringify({ alg: 'HS256', typ: 'JWT' }), 'utf8').toString('base64url');
  const encodedPayload = Buffer.from(JSON.stringify(payloadObj), 'utf8').toString('base64url');
  const signingInput = `${encodedHeader}.${encodedPayload}`;
  const signature = crypto
    .createHmac('sha256', jwtSecret)
    .update(signingInput)
    .digest('base64url');
  return `${signingInput}.${signature}`;
}

describe('Logout API & Profile Preservation — POST /api/auth/logout (Phase 2.6)', () => {
  it('1. clears AUTH_COOKIE_NAME immediately with matching path and security attributes and emits no JWT', async () => {
    const logger = createSpyLogger();
    const env = createTestEnv();
    const app = createApp({ env, logger });
    const validToken = signAuthToken({
      subject: new mongoose.Types.ObjectId().toString(),
      jwtSecret: env.jwtSecret,
      expiresInMs: env.cookie.maxAgeMs,
    });

    const res = await request(app)
      .post('/api/auth/logout')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${validToken}`)
      .expect(200);

    assert.equal(res.body.success, true);
    assert.equal(res.body.message, 'User logged out successfully.');
    assert.equal(res.body.data, null);

    const parsedCookie = parseSetCookieHeader(res.headers['set-cookie'], AUTH_COOKIE_NAME);
    assert.equal(parsedCookie.value, '');
    assert.equal(parsedCookie.attrs.path, '/');
    assert.equal(parsedCookie.attrs.httponly, true);
    assert.equal(parsedCookie.attrs.samesite, 'Lax');
    assert.equal(parsedCookie.attrs['max-age'], undefined);
    assert.ok(parsedCookie.attrs.expires);
    assert.ok(Date.parse(parsedCookie.attrs.expires) <= Date.now());
    assert.equal(parsedCookie.attrs.expires, 'Thu, 01 Jan 1970 00:00:00 GMT');

    const serializedBody = JSON.stringify(res.body);
    const serializedLogs = JSON.stringify(logger.entries);
    assert.equal(serializedBody.includes('eyJ'), false);
    assert.equal(serializedBody.includes(validToken), false);
    assert.equal(serializedBody.includes('token'), false);
    assert.equal(serializedLogs.includes(validToken), false);
    assert.equal(serializedLogs.includes(env.jwtSecret), false);
  });

  it('2. preserves production Secure and SameSite cookie attributes when clearing cookie without maxAge', async () => {
    const prodEnv = createTestEnv({
      NODE_ENV: 'production',
      JWT_SECRET: '9fK!mP2xQ7#vL4wZ8@nR6tB3yD5hJ1cN',
      COOKIE_SECURE: 'true',
      COOKIE_SAME_SITE: 'none',
    });

    const loginCookieOpts = buildAuthCookieOptions(prodEnv);
    const clearCookieOpts = buildClearAuthCookieOptions(prodEnv);
    assert.equal(clearCookieOpts.httpOnly, loginCookieOpts.httpOnly);
    assert.equal(clearCookieOpts.secure, loginCookieOpts.secure);
    assert.equal(clearCookieOpts.sameSite, loginCookieOpts.sameSite);
    assert.equal(clearCookieOpts.path, loginCookieOpts.path);
    assert.equal(clearCookieOpts.maxAge, undefined);
    assert.equal(clearCookieOpts.expires, undefined);

    const prodApp = createApp({ env: prodEnv, logger: createSpyLogger() });
    const res = await request(prodApp).post('/api/auth/logout').expect(200);

    const parsedCookie = parseSetCookieHeader(res.headers['set-cookie'], AUTH_COOKIE_NAME);
    assert.equal(parsedCookie.value, '');
    assert.equal(parsedCookie.attrs.httponly, true);
    assert.equal(parsedCookie.attrs.secure, true);
    assert.equal(parsedCookie.attrs.samesite, 'None');
    assert.equal(parsedCookie.attrs.path, '/');
    assert.equal(parsedCookie.attrs['max-age'], undefined);
    assert.equal(parsedCookie.attrs.expires, 'Thu, 01 Jan 1970 00:00:00 GMT');
  });

  it('3. allows logout without a cookie, with expired cookie, with malformed cookie, and repeatedly', async () => {
    const env = createTestEnv({ AUTH_RATE_LIMIT_MAX_REQUESTS: '1' });
    const app = createApp({ env, logger: createSpyLogger() });
    const nowSec = Math.floor(Date.now() / 1000);
    const expiredJwt = signCustomJwt(
      { sub: new mongoose.Types.ObjectId().toString(), iat: nowSec - 600, exp: nowSec - 30 },
      env.jwtSecret,
    );

    // No cookie
    const noCookieRes = await request(app).post('/api/auth/logout').expect(200);
    assert.equal(parseSetCookieHeader(noCookieRes.headers['set-cookie'], AUTH_COOKIE_NAME).value, '');

    // Expired cookie
    const expiredRes = await request(app)
      .post('/api/auth/logout')
      .set('Cookie', `${AUTH_COOKIE_NAME}=${expiredJwt}`)
      .expect(200);
    assert.equal(parseSetCookieHeader(expiredRes.headers['set-cookie'], AUTH_COOKIE_NAME).value, '');

    // Malformed cookie
    const malformedRes = await request(app)
      .post('/api/auth/logout')
      .set('Cookie', `${AUTH_COOKIE_NAME}=not-a-valid-jwt`)
      .expect(200);
    assert.equal(parseSetCookieHeader(malformedRes.headers['set-cookie'], AUTH_COOKIE_NAME).value, '');

    // Repeated calls exceed AUTH_RATE_LIMIT_MAX_REQUESTS=1 without blocking normal logout
    for (let i = 0; i < 5; i += 1) {
      const repeatRes = await request(app).post('/api/auth/logout').expect(200);
      assert.equal(repeatRes.body.success, true);
      assert.equal(parseSetCookieHeader(repeatRes.headers['set-cookie'], AUTH_COOKIE_NAME).value, '');
    }

    // Dedicated logout rate-limiter override still enforces 429 cleanly when exceeded
    const boundedApp = createApp({
      env,
      logger: createSpyLogger(),
      authDeps: {
        logoutRateLimiter: createGeneralRateLimiter(env, { windowMs: 60000, max: 2 }),
      },
    });
    await request(boundedApp).post('/api/auth/logout').expect(200);
    await request(boundedApp).post('/api/auth/logout').expect(200);
    const limitedRes = await request(boundedApp).post('/api/auth/logout').expect(429);
    assert.equal(limitedRes.body.success, false);
    assert.equal(limitedRes.body.error.code, 'RATE_LIMIT_EXCEEDED');
    assert.equal(limitedRes.headers['set-cookie'], undefined);
  });

  it('4. rejects unexpected query params, body properties, operator keys, and prototype keys on logout', async () => {
    const env = createTestEnv();
    const app = createApp({ env, logger: createSpyLogger() });

    await request(app).post('/api/auth/logout?redirect=https://evil.example.com').expect(400);
    await request(app).post('/api/auth/logout').send({ userId: '123' }).expect(400);
    await request(app).post('/api/auth/logout').send({ $where: '1 == 1' }).expect(400);
    await request(app).post('/api/auth/logout').send(['unexpected']).expect(400);
    const protoRes = await request(app)
      .post('/api/auth/logout')
      .set('Content-Type', 'application/json')
      .send('{"__proto__":{"isAdmin":true}}')
      .expect(400);
    assert.equal(protoRes.body.error.code, 'VALIDATION_ERROR');
    assert.equal(({}).isAdmin, undefined);

    // Explicit empty JSON object {} is accepted cleanly
    await request(app).post('/api/auth/logout').send({}).expect(200);
  });

  it('5. completes real HTTP cookie lifecycle (register -> login -> /me -> logout -> /me rejected) and keeps public routes working', async () => {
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
          // 1. Register user
          const regRes = await fetch(`${baseUrl}/api/auth/register`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              name: 'Dr. Nina Patel',
              email: 'Nina.Patel@Example.COM',
              password: 'StrongPassword123!',
            }),
          });
          assert.equal(regRes.status, 201);
          const regBody = await regRes.json();

          // 2. Login and obtain HttpOnly cookie
          const loginRes = await fetch(`${baseUrl}/api/auth/login`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              email: 'nina.patel@example.com',
              password: 'StrongPassword123!',
            }),
          });
          assert.equal(loginRes.status, 200);
          const loginSetCookie = loginRes.headers.get('set-cookie');
          assert.ok(loginSetCookie && loginSetCookie.startsWith(`${AUTH_COOKIE_NAME}=`));
          const activeCookiePair = loginSetCookie.split(';')[0];

          // 3. Protected profile endpoint succeeds with valid cookie and returns safe DTO
          const meBeforeLogout = await fetch(`${baseUrl}/api/auth/me`, {
            headers: { Cookie: activeCookiePair },
          });
          assert.equal(meBeforeLogout.status, 200);
          const meBeforeBody = await meBeforeLogout.json();
          assert.deepEqual(Object.keys(meBeforeBody.data.user).sort(), [
            'createdAt',
            'email',
            'id',
            'name',
            'updatedAt',
          ]);
          assert.equal(meBeforeBody.data.user.id, regBody.data.user.id);
          assert.equal(Object.hasOwn(meBeforeBody.data.user, 'password'), false);

          // 4. Logout clears the cookie
          const logoutRes = await fetch(`${baseUrl}/api/auth/logout`, {
            method: 'POST',
            headers: { Cookie: activeCookiePair },
          });
          assert.equal(logoutRes.status, 200);
          const logoutSetCookie = logoutRes.headers.get('set-cookie');
          assert.ok(logoutSetCookie && logoutSetCookie.startsWith(`${AUTH_COOKIE_NAME}=;`));
          assert.ok(logoutSetCookie.includes('Expires=Thu, 01 Jan 1970 00:00:00 GMT'));
          assert.ok(logoutSetCookie.includes('HttpOnly'));
          const clearedCookiePair = logoutSetCookie.split(';')[0];
          assert.equal(clearedCookiePair, `${AUTH_COOKIE_NAME}=`);

          // 5. Protected /api/auth/me rejects both cleared cookie and anonymous requests
          const meWithClearedCookie = await fetch(`${baseUrl}/api/auth/me`, {
            headers: { Cookie: clearedCookiePair },
          });
          assert.equal(meWithClearedCookie.status, 401);

          const meAnonymous = await fetch(`${baseUrl}/api/auth/me`);
          assert.equal(meAnonymous.status, 401);

          // 6. Health endpoints remain public
          const healthRes = await fetch(`${baseUrl}/api/health`);
          assert.equal(healthRes.status, 200);
          const liveRes = await fetch(`${baseUrl}/api/health/live`);
          assert.equal(liveRes.status, 200);
        },
      );
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });
});
